#!/usr/bin/env python3
"""f64 Vulkan uncertainty stock quantiles (Plan 21, task 21.2.2).

Runs `uncertainty.comp` over `soilmotif.draws.v1` cases (README.md). Draws are uploaded once per
pixel tile into DEVICE_LOCAL buffers and stay resident; `query(z_a, z_b)` re-records and submits
the dispatch, then reads the `[P][3]` quantiles back. Reuses the ctypes plumbing of
`../xql-stock/gpu.py` (instance, device, shaderFloat64, queue, command pool).

CLI: `gpu.py --case-dir D [--device-match NAME] [--tile-pixels T]` compares the output with
`D/quantiles.f64` and never writes into `D`.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SHADER = HERE / "uncertainty.comp"
PRECISIONS = ("f64", "f32")
XQL_GPU = HERE.parent / "xql-stock" / "gpu.py"
DEFAULT_SPV_DIR = Path("/tmp/opencode/soilmotif-uncertainty-quantiles/spv")
DEFAULT_TILE = 32768
MAX_TILE = 32768
MAX_N = 512
LOCAL_SIZE_X = 64
TOL_ABS = 1e-12
TOL_REL = 1e-12

VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6
VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46
VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1
VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2
VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4
VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x8
VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800
VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000
VK_PIPELINE_STAGE_HOST_BIT = 0x4000
VK_ACCESS_HOST_READ_BIT = 0x2000
VK_ACCESS_SHADER_READ_BIT = 0x20
VK_ACCESS_SHADER_WRITE_BIT = 0x40
VK_ACCESS_TRANSFER_READ_BIT = 0x800
VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000
VK_SHADER_STAGE_COMPUTE = 0x20
VK_SUCCESS = 0
UINT64_MAX = 0xFFFFFFFFFFFFFFFF

VkHandle = ctypes.c_uint64
VkFlags = ctypes.c_uint32
VkDeviceSize = ctypes.c_uint64


def _load_xql() -> Any:
    spec = importlib.util.spec_from_file_location("xql_stock_gpu", XQL_GPU)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {XQL_GPU}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


xql = _load_xql()
VulkanStockRunner = xql.VulkanStockRunner
VkBufferCreateInfo = xql.VkBufferCreateInfo
VkMemoryRequirements = xql.VkMemoryRequirements
VkMemoryAllocateInfo = xql.VkMemoryAllocateInfo
VkDescriptorSetLayoutBinding = xql.VkDescriptorSetLayoutBinding
VkDescriptorSetLayoutCreateInfo = xql.VkDescriptorSetLayoutCreateInfo
VkPushConstantRange = xql.VkPushConstantRange
VkPipelineLayoutCreateInfo = xql.VkPipelineLayoutCreateInfo
VkPipelineShaderStageCreateInfo = xql.VkPipelineShaderStageCreateInfo
VkComputePipelineCreateInfo = xql.VkComputePipelineCreateInfo
VkDescriptorPoolSize = xql.VkDescriptorPoolSize
VkDescriptorPoolCreateInfo = xql.VkDescriptorPoolCreateInfo
VkDescriptorSetAllocateInfo = xql.VkDescriptorSetAllocateInfo
VkDescriptorBufferInfo = xql.VkDescriptorBufferInfo
VkWriteDescriptorSet = xql.VkWriteDescriptorSet
VkCommandBufferAllocateInfo = xql.VkCommandBufferAllocateInfo
VkCommandBufferBeginInfo = xql.VkCommandBufferBeginInfo
VkSubmitInfo = xql.VkSubmitInfo
VkFenceCreateInfo = xql.VkFenceCreateInfo
VkPhysicalDeviceProperties = xql.VkPhysicalDeviceProperties


class VkBufferCopy(ctypes.Structure):
    _fields_ = [("srcOffset", VkDeviceSize), ("dstOffset", VkDeviceSize), ("size", VkDeviceSize)]


class VkMemoryBarrier(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("srcAccessMask", VkFlags),
        ("dstAccessMask", VkFlags),
    ]


class VkMappedMemoryRange(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("memory", VkHandle),
        ("offset", VkDeviceSize),
        ("size", VkDeviceSize),
    ]


def _check(res: int, what: str) -> None:
    if res != VK_SUCCESS:
        raise RuntimeError(f"Vulkan call failed: {what} returned {res}")


def _flag_names(flags: int) -> str:
    names = []
    for bit, name in [
        (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, "DEVICE_LOCAL"),
        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, "HOST_VISIBLE"),
        (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, "HOST_COHERENT"),
        (VK_MEMORY_PROPERTY_HOST_CACHED_BIT, "HOST_CACHED"),
    ]:
        if flags & bit:
            names.append(name)
    return "|".join(names) or "none"


@dataclass
class Buf:
    buf: VkHandle
    mem: VkHandle
    nbytes: int
    flags: int
    ptr: ctypes.c_void_p | None = None
    needs_invalidate: bool = False


@dataclass
class Tile:
    p0: int
    pn: int
    prm: Buf
    msk: Buf
    px: Buf
    out: Buf
    rb: Buf
    desc: VkHandle
    cb_up: ctypes.c_void_p
    cb_comp: ctypes.c_void_p
    cb_rb: ctypes.c_void_p
    fence: VkHandle
    fence_rb: VkHandle


@dataclass
class Case:
    p: int
    n: int
    z_a: float
    z_b: float
    ascending: bool
    params: np.ndarray  # '<f8' [P][N][2]
    mask: np.ndarray  # '<u4' [P][N]
    pixels: np.ndarray  # '<f8' [P][5]


def compile_variant(precision: str, spv_path: Path) -> Path:
    """f64 uses the shared mtime-cached compile; f32 adds -DUSE_F32 (glslc only, always rebuilt)."""
    if precision == "f64":
        return xql.compile_shader(SHADER, spv_path)
    if precision != "f32":
        raise ValueError(f"precision must be one of {PRECISIONS}")
    glslc = shutil.which("glslc")
    if glslc is None:
        raise RuntimeError("glslc not found on PATH (needed for the f32 variant)")
    spv_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [glslc, "--target-env=vulkan1.3", "-O", "-DUSE_F32", str(SHADER), "-o", str(spv_path)],
        check=True,
    )
    return spv_path


def error_report(got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    """f32 error against the f64 oracle: max abs and rel over pixels finite in both, plus pattern counts."""
    gn, rn = np.isnan(got), np.isnan(ref)
    both = ~gn & ~rn & np.isfinite(got) & np.isfinite(ref)
    err = np.abs(got - ref)
    nz = both & (np.abs(ref) > 0)
    max_abs = float(err[both].max()) if both.any() else 0.0
    max_rel = float((err[nz] / np.abs(ref[nz])).max()) if nz.any() else 0.0
    return {
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "nan_pattern_mismatches": int(np.count_nonzero(gn != rn)),
        "pixels": int(ref.shape[0]),
    }


def load_case(case_dir: Path) -> Case:
    import json

    meta = json.loads((case_dir / "case.json").read_text())
    p, n = int(meta["P"]), int(meta["N"])
    params = np.fromfile(case_dir / "params.f64", dtype="<f8")
    mask = np.fromfile(case_dir / "mask.u32", dtype="<u4")
    pixels = np.fromfile(case_dir / "pixels.f64", dtype="<f8")
    if params.size != p * n * 2 or mask.size != p * n or pixels.size != p * 5:
        raise ValueError(f"{case_dir}: array sizes do not match P={p} N={n}")
    return Case(
        p=p,
        n=n,
        z_a=float(meta["z_a"]),
        z_b=float(meta["z_b"]),
        ascending=bool(meta["ascending"]),
        params=params.reshape(p, n, 2),
        mask=mask.reshape(p, n),
        pixels=pixels.reshape(p, 5),
    )


def compare(got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    """NaN must agree exactly; finite values within |a-b| <= 1e-12 + 1e-12*|b|. Infs are errors."""
    gn, rn = np.isnan(got), np.isnan(ref)
    nan_mismatch = int(np.count_nonzero(gn != rn))
    inf_bad = int(np.count_nonzero(np.isinf(got) | np.isinf(ref)))
    both = ~gn & ~rn & np.isfinite(got) & np.isfinite(ref)
    err = np.abs(got - ref)
    tol = TOL_ABS + TOL_REL * np.abs(ref)
    value_bad = int(np.count_nonzero(both & ~(err <= tol)))
    max_abs = float(err[both].max()) if both.any() else 0.0
    return {
        "mismatches": nan_mismatch + inf_bad + value_bad,
        "max_abs_err": max_abs,
        "nan_pixels": int(rn.sum()),
    }


class UncertaintyRunner(VulkanStockRunner):
    """Resident-draw runner for uncertainty.comp; one descriptor set and command buffers per tile."""

    def __init__(
        self,
        spv_path: Path,
        device_index: int | None = None,
        device_match: str | None = None,
        tile_pixels: int = DEFAULT_TILE,
        precision: str = "f64",
    ) -> None:
        if not 1 <= tile_pixels <= MAX_TILE:
            raise ValueError(f"tile_pixels must be in [1, {MAX_TILE}]")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        self.precision = precision
        self.elem = 8 if precision == "f64" else 4  # bytes per real value on the device
        # Inherited init builds an unused 8-binding layout and pipeline from this module.
        super().__init__(spv_path, device_index=device_index, device_match=device_match)
        # The inherited selection falls back to another device when nothing matches; refuse that.
        if device_match and device_index is None and device_match.lower() not in self.device_info["name"].lower():
            names = ", ".join(repr(d["name"]) for d in self.devices_info) or "none"
            super().close()
            raise RuntimeError(f"no Vulkan device matches {device_match!r}; available: {names}")
        self.tile_pixels = tile_pixels
        self.tiles: list[Tile] = []
        self.out_host: np.ndarray | None = None
        self.mem_report: dict[str, str] = {}
        self.case: Case | None = None
        self._declare_protos()
        self._build_pipeline()
        # Driver version is not in the inherited device_info; read it from the same physical device.
        self.lib.vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        props = VkPhysicalDeviceProperties()
        self.lib.vkGetPhysicalDeviceProperties(self.phys_dev, ctypes.byref(props))
        self.driver_version = int(props.driverVersion)
        self.device_info["driver_version"] = self.driver_version

    # ---- ctypes prototypes (argtypes set on every call this class makes) -------------------
    def _declare_protos(self) -> None:
        L = self.lib
        P = ctypes.c_void_p
        U32 = ctypes.c_uint32
        I32 = ctypes.c_int32
        U64 = ctypes.c_uint64
        protos = {
            "vkCreateDescriptorSetLayout": [P, P, P, P],
            "vkCreatePipelineLayout": [P, P, P, P],
            "vkCreateComputePipelines": [P, VkHandle, U32, P, P, P],
            "vkCreateDescriptorPool": [P, P, P, P],
            "vkAllocateDescriptorSets": [P, P, P],
            "vkUpdateDescriptorSets": [P, U32, P, U32, P],
            "vkCreateBuffer": [P, P, P, P],
            "vkGetBufferMemoryRequirements": [P, VkHandle, P],
            "vkAllocateMemory": [P, P, P, P],
            "vkBindBufferMemory": [P, VkHandle, VkHandle, VkDeviceSize],
            "vkMapMemory": [P, VkHandle, VkDeviceSize, VkDeviceSize, U32, P],
            "vkFreeMemory": [P, VkHandle, P],
            "vkDestroyBuffer": [P, VkHandle, P],
            "vkDestroyDescriptorPool": [P, VkHandle, P],
            "vkDestroyDescriptorSetLayout": [P, VkHandle, P],
            "vkDestroyPipeline": [P, VkHandle, P],
            "vkDestroyPipelineLayout": [P, VkHandle, P],
            "vkDestroyFence": [P, VkHandle, P],
            "vkAllocateCommandBuffers": [P, P, P],
            "vkFreeCommandBuffers": [P, VkHandle, U32, P],
            "vkResetCommandBuffer": [P, U32],
            "vkBeginCommandBuffer": [P, P],
            "vkEndCommandBuffer": [P],
            "vkCmdBindPipeline": [P, I32, VkHandle],
            "vkCmdBindDescriptorSets": [P, I32, VkHandle, U32, U32, P, U32, P],
            "vkCmdPushConstants": [P, VkHandle, U32, U32, U32, P],
            "vkCmdDispatch": [P, U32, U32, U32],
            "vkCmdCopyBuffer": [P, VkHandle, VkHandle, U32, P],
            "vkCmdPipelineBarrier": [P, U32, U32, U32, U32, P, U32, P, U32, P],
            "vkQueueSubmit": [P, U32, P, VkHandle],
            "vkCreateFence": [P, P, P, P],
            "vkResetFences": [P, U32, P],
            "vkWaitForFences": [P, U32, P, U32, U64],
            "vkInvalidateMappedMemoryRanges": [P, U32, P],
        }
        for name, args in protos.items():
            fn = getattr(L, name)
            fn.argtypes = args
            fn.restype = ctypes.c_int32

    def _build_pipeline(self) -> None:
        L = self.lib
        bindings = (VkDescriptorSetLayoutBinding * 4)()
        for b in range(4):
            bindings[b] = VkDescriptorSetLayoutBinding(
                binding=b,
                descriptorType=7,  # STORAGE_BUFFER
                descriptorCount=1,
                stageFlags=VK_SHADER_STAGE_COMPUTE,
            )
        dslci = VkDescriptorSetLayoutCreateInfo(
            sType=32, bindingCount=4, pBindings=bindings
        )
        self.ds4 = VkHandle()
        _check(L.vkCreateDescriptorSetLayout(self.device, ctypes.byref(dslci), None, ctypes.byref(self.ds4)), "vkCreateDescriptorSetLayout")
        pcr = VkPushConstantRange(stageFlags=VK_SHADER_STAGE_COMPUTE, offset=0, size=32)
        plci = VkPipelineLayoutCreateInfo(
            sType=30,
            setLayoutCount=1,
            pSetLayouts=ctypes.pointer(self.ds4),
            pushConstantRangeCount=1,
            pPushConstantRanges=ctypes.pointer(pcr),
        )
        self.pipe4 = VkHandle()
        _check(L.vkCreatePipelineLayout(self.device, ctypes.byref(plci), None, ctypes.byref(self.pipe4)), "vkCreatePipelineLayout")
        stage = VkPipelineShaderStageCreateInfo(
            sType=18, stage=VK_SHADER_STAGE_COMPUTE, module=self.shader_module, pName=b"main"
        )
        cpci = VkComputePipelineCreateInfo(sType=29, stage=stage, layout=self.pipe4)
        self.pipe = VkHandle()
        _check(
            L.vkCreateComputePipelines(self.device, VkHandle(0), 1, ctypes.byref(cpci), None, ctypes.byref(self.pipe)),
            "vkCreateComputePipelines",
        )

    # ---- memory ----------------------------------------------------------------------------
    def _pick_mem(self, bits: int, combos: list[int]) -> tuple[int, int]:
        """First memory type (in preference order) whose flags contain each combo in turn."""
        for want in combos:
            for i in range(self.mem_props.memoryTypeCount):
                flags = self.mem_props.memoryTypes[i].propertyFlags
                if (bits & (1 << i)) and (flags & want) == want:
                    return i, flags
        raise RuntimeError(f"No memory type for flags {_flag_names(combos[0])} (bits={bits:#x})")

    def _alloc(self, nbytes: int, usage: int, combos: list[int], what: str) -> Buf:
        bci = VkBufferCreateInfo(
            sType=12, size=max(nbytes, 8), usage=usage, sharingMode=0
        )
        buf = VkHandle()
        _check(self.lib.vkCreateBuffer(self.device, ctypes.byref(bci), None, ctypes.byref(buf)), "vkCreateBuffer")
        req = VkMemoryRequirements()
        self.lib.vkGetBufferMemoryRequirements(self.device, buf, ctypes.byref(req))
        idx, flags = self._pick_mem(req.memoryTypeBits, combos)
        mai = VkMemoryAllocateInfo(sType=5, allocationSize=req.size, memoryTypeIndex=idx)
        mem = VkHandle()
        _check(self.lib.vkAllocateMemory(self.device, ctypes.byref(mai), None, ctypes.byref(mem)), "vkAllocateMemory")
        _check(self.lib.vkBindBufferMemory(self.device, buf, mem, VkDeviceSize(0)), "vkBindBufferMemory")
        self.mem_report.setdefault(what, f"{_flag_names(flags)} (type {idx})")
        return Buf(buf=buf, mem=mem, nbytes=nbytes, flags=flags)

    def _free(self, b: Buf) -> None:
        self.lib.vkDestroyBuffer(self.device, b.buf, None)
        self.lib.vkFreeMemory(self.device, b.mem, None)

    def _map(self, b: Buf) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        _check(self.lib.vkMapMemory(self.device, b.mem, VkDeviceSize(0), VkDeviceSize(b.nbytes), 0, ctypes.byref(ptr)), "vkMapMemory")
        return ptr

    def _barrier(self, cb: ctypes.c_void_p, src_stage: int, dst_stage: int, src_acc: int, dst_acc: int) -> None:
        mb = VkMemoryBarrier(sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER, srcAccessMask=src_acc, dstAccessMask=dst_acc)
        self.lib.vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, ctypes.byref(mb), 0, None, 0, None)

    def _begin(self, cb: ctypes.c_void_p) -> None:
        _check(self.lib.vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer")
        cbi = VkCommandBufferBeginInfo(sType=42, flags=0)
        _check(self.lib.vkBeginCommandBuffer(cb, ctypes.byref(cbi)), "vkBeginCommandBuffer")

    def _submit(self, cb: ctypes.c_void_p, fence: VkHandle) -> None:
        si = VkSubmitInfo(sType=4, commandBufferCount=1, pCommandBuffers=ctypes.pointer(cb))
        _check(self.lib.vkQueueSubmit(self.queue, 1, ctypes.byref(si), fence), "vkQueueSubmit")

    def _wait(self, fences: list[VkHandle]) -> None:
        arr = (VkHandle * len(fences))(*fences)
        _check(
            self.lib.vkWaitForFences(self.device, len(fences), arr, 1, UINT64_MAX),
            "vkWaitForFences",
        )

    def _new_fence(self) -> VkHandle:
        fci = VkFenceCreateInfo(sType=8, flags=0)
        f = VkHandle()
        _check(self.lib.vkCreateFence(self.device, ctypes.byref(fci), None, ctypes.byref(f)), "vkCreateFence")
        return f

    # ---- resident data ---------------------------------------------------------------------
    def _free_resident(self) -> None:
        if not self.tiles:
            return
        self.lib.vkDeviceWaitIdle(self.device)
        for t in self.tiles:
            for b in (t.prm, t.msk, t.px, t.out, t.rb):
                self._free(b)
            self.lib.vkDestroyFence(self.device, t.fence, None)
            self.lib.vkDestroyFence(self.device, t.fence_rb, None)
        self.lib.vkFreeCommandBuffers(
            self.device, self.cmd_pool, len(self._cb_list), self._cb_list
        )
        self.lib.vkDestroyDescriptorPool(self.device, self.tile_pool, None)
        self.tiles = []

    def upload(self, case: Case) -> dict[str, float]:
        """Copy draws, masks and pixel properties to resident DEVICE_LOCAL tiles. Returns timings."""
        if not 1 <= case.n <= MAX_N:
            raise ValueError(f"N={case.n} outside [1, {MAX_N}]")
        if case.p < 1:
            raise ValueError("P must be >= 1")
        self._free_resident()
        self.case = case
        # Pre-touched output, reused by every query so first-touch faults stay out of readback_s.
        self.out_host = np.zeros((case.p, 3), dtype="<f8")
        self.out_host.fill(0.0)
        t_tiles = (case.p + self.tile_pixels - 1) // self.tile_pixels
        pool_size = VkDescriptorPoolSize(type=7, descriptorCount=4 * t_tiles)
        dpci = VkDescriptorPoolCreateInfo(sType=33, maxSets=t_tiles, poolSizeCount=1, pPoolSizes=ctypes.pointer(pool_size))
        self.tile_pool = VkHandle()
        _check(self.lib.vkCreateDescriptorPool(self.device, ctypes.byref(dpci), None, ctypes.byref(self.tile_pool)), "vkCreateDescriptorPool")

        cbs = (ctypes.c_void_p * (3 * t_tiles))()
        self._cb_list = cbs
        cbai = VkCommandBufferAllocateInfo(sType=40, commandPool=self.cmd_pool, level=0, commandBufferCount=3 * t_tiles)
        _check(self.lib.vkAllocateCommandBuffers(self.device, ctypes.byref(cbai), cbs), "vkAllocateCommandBuffers")

        dev_combo = [VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT]
        stage_combo = [VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT]
        rb_combos = [
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        ]
        storage_src = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
        storage_dst = VK_BUFFER_USAGE_TRANSFER_DST_BIT
        storage = 0x20  # STORAGE_BUFFER
        upload_s = 0.0
        # f32: host narrowing happens in srcs below, before t0, so it is outside upload_s.
        real = "<f8" if self.precision == "f64" else "<f4"
        for ti in range(t_tiles):
            p0 = ti * self.tile_pixels
            pn = min(self.tile_pixels, case.p - p0)
            srcs = [
                np.ascontiguousarray(case.params[p0 : p0 + pn], dtype=real).ravel(),
                np.ascontiguousarray(case.mask[p0 : p0 + pn], dtype="<u4").ravel(),
                np.ascontiguousarray(case.pixels[p0 : p0 + pn], dtype=real).ravel(),
            ]
            dev = [
                self._alloc(srcs[0].nbytes, storage | storage_dst, dev_combo, "resident draws (params)"),
                self._alloc(srcs[1].nbytes, storage | storage_dst, dev_combo, "resident masks"),
                self._alloc(srcs[2].nbytes, storage | storage_dst, dev_combo, "resident pixels"),
            ]
            out = self._alloc(pn * 3 * self.elem, storage | storage_src, dev_combo, "resident output")
            rb = self._alloc(pn * 3 * self.elem, storage_dst, rb_combos, "readback staging")
            rb.ptr = self._map(rb)
            rb.needs_invalidate = not (rb.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            stage = [
                self._alloc(a.nbytes, storage_src, stage_combo, "upload staging") for a in srcs
            ]
            # Upload timer: staging memcpy, record, submit, fence wait.
            cb_up = ctypes.c_void_p(cbs[3 * ti])
            fence = self._new_fence()
            t0 = time.perf_counter()
            for st, a in zip(stage, srcs):
                ptr = self._map(st)
                ctypes.memmove(ptr, a.ctypes.data, a.nbytes)
                self.lib.vkUnmapMemory(self.device, st.mem)
            self._begin(cb_up)
            for st, d in zip(stage, dev):
                region = VkBufferCopy(0, 0, st.nbytes)
                self.lib.vkCmdCopyBuffer(cb_up, st.buf, d.buf, 1, ctypes.byref(region))
            self._barrier(cb_up, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT)
            _check(self.lib.vkEndCommandBuffer(cb_up), "vkEndCommandBuffer(upload)")
            self._submit(cb_up, fence)
            self._wait([fence])
            upload_s += time.perf_counter() - t0
            self.lib.vkDestroyFence(self.device, fence, None)
            for st in stage:
                self._free(st)

            # Descriptor set for this tile: bindings 0..3 = draws, masks, pixels, output.
            dsai = VkDescriptorSetAllocateInfo(sType=34, descriptorPool=self.tile_pool, descriptorSetCount=1, pSetLayouts=ctypes.pointer(self.ds4))
            desc = VkHandle()
            _check(self.lib.vkAllocateDescriptorSets(self.device, ctypes.byref(dsai), ctypes.byref(desc)), "vkAllocateDescriptorSets")
            bufs = [dev[0], dev[1], dev[2], out]
            infos = (VkDescriptorBufferInfo * 4)()
            writes = (VkWriteDescriptorSet * 4)()
            for b, bf in enumerate(bufs):
                infos[b] = VkDescriptorBufferInfo(buffer=bf.buf, offset=0, range=xql.VK_WHOLE_SIZE)
                writes[b] = VkWriteDescriptorSet(
                    sType=35, dstSet=desc, dstBinding=b, descriptorCount=1,
                    descriptorType=7, pBufferInfo=ctypes.pointer(infos[b]),
                )
            self.lib.vkUpdateDescriptorSets(self.device, 4, writes, 0, None)

            # Readback copy (recorded once; submitted per query).
            cb_rb = ctypes.c_void_p(cbs[3 * ti + 2])
            self._begin(cb_rb)
            region = VkBufferCopy(0, 0, pn * 3 * self.elem)
            self.lib.vkCmdCopyBuffer(cb_rb, out.buf, rb.buf, 1, ctypes.byref(region))
            self._barrier(cb_rb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT)
            _check(self.lib.vkEndCommandBuffer(cb_rb), "vkEndCommandBuffer(readback)")

            self.tiles.append(
                Tile(
                    p0=p0, pn=pn, prm=dev[0], msk=dev[1], px=dev[2], out=out, rb=rb,
                    desc=desc, cb_up=cb_up, cb_comp=ctypes.c_void_p(cbs[3 * ti + 1]),
                    cb_rb=cb_rb, fence=self._new_fence(), fence_rb=self._new_fence(),
                )
            )
        return {"upload_s": upload_s, "tiles": float(t_tiles)}

    def query(self, z_a: float, z_b: float) -> dict[str, Any]:
        """Quantiles [P][3] for new bounds using resident draws. Returns timings and the array.

        The returned array is the runner's reused buffer and is overwritten by the next query;
        callers must copy it if they need to keep it.
        """
        if self.case is None:
            raise RuntimeError("upload() has not been called")
        if not (np.isfinite(z_a) and np.isfinite(z_b)):
            raise ValueError("z_a and z_b must be finite")
        case = self.case
        asc = 1 if case.ascending else 0
        if self.elem == 8:
            pk = struct.pack("<IIIIdd", 0, case.n, asc, 0, float(z_a), float(z_b))
        else:  # f32 shader reads two floats at offsets 16 and 20; the rest of the 32-byte range is padding
            pk = struct.pack("<IIIIff", 0, case.n, asc, 0, float(z_a), float(z_b)) + bytes(8)
        push = []
        for t in self.tiles:
            b = bytearray(pk)
            struct.pack_into("<I", b, 0, t.pn)
            push.append((t, ctypes.create_string_buffer(bytes(b), 32)))
        out = self.out_host

        # Dispatch timer: record compute per tile, one submit per tile, one wait at the end.
        t0 = time.perf_counter()
        for t, pc in push:
            self._begin(t.cb_comp)
            self.lib.vkCmdBindPipeline(t.cb_comp, 1, self.pipe)
            self.lib.vkCmdBindDescriptorSets(t.cb_comp, 1, self.pipe4, 0, 1, ctypes.byref(t.desc), 0, None)
            self.lib.vkCmdPushConstants(t.cb_comp, self.pipe4, VK_SHADER_STAGE_COMPUTE, 0, 32, pc)
            self.lib.vkCmdDispatch(t.cb_comp, t.pn, 1, 1)
            self._barrier(t.cb_comp, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT)
            _check(self.lib.vkEndCommandBuffer(t.cb_comp), "vkEndCommandBuffer(compute)")
            _check(self.lib.vkResetFences(self.device, 1, ctypes.byref(t.fence)), "vkResetFences")
            self._submit(t.cb_comp, t.fence)
        self._wait([t.fence for t in self.tiles])
        dispatch_s = time.perf_counter() - t0

        # Readback timer: one copy submit per tile, one wait, optional invalidate, host memcpy.
        t1 = time.perf_counter()
        for t in self.tiles:
            _check(self.lib.vkResetFences(self.device, 1, ctypes.byref(t.fence_rb)), "vkResetFences")
            self._submit(t.cb_rb, t.fence_rb)
        self._wait([t.fence_rb for t in self.tiles])
        for t in self.tiles:
            if t.rb.needs_invalidate:
                rng = VkMappedMemoryRange(
                    sType=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, memory=t.rb.mem,
                    offset=0, size=xql.VK_WHOLE_SIZE,
                )
                _check(self.lib.vkInvalidateMappedMemoryRanges(self.device, 1, ctypes.byref(rng)), "vkInvalidateMappedMemoryRanges")
            if self.elem == 8:
                ctypes.memmove(out.ctypes.data + t.p0 * 3 * 8, t.rb.ptr, t.pn * 3 * 8)
            else:  # widen f32 readback into the f64 host array (inside readback_s)
                raw = (ctypes.c_char * (t.pn * 3 * 4)).from_address(t.rb.ptr.value)
                out[t.p0 : t.p0 + t.pn] = np.frombuffer(raw, dtype="<f4").reshape(t.pn, 3)
        readback_s = time.perf_counter() - t1
        return {"dispatch_s": dispatch_s, "readback_s": readback_s, "out": out}

    def close(self) -> None:
        if self.device is not None:
            self.lib.vkDeviceWaitIdle(self.device)
            self._free_resident()
            self.lib.vkDestroyPipeline(self.device, self.pipe, None)
            self.lib.vkDestroyPipelineLayout(self.device, self.pipe4, None)
            self.lib.vkDestroyDescriptorSetLayout(self.device, self.ds4, None)
        super().close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Vulkan uncertainty stock quantiles; compares with quantiles.f64.")
    ap.add_argument("--case-dir", type=Path, required=True)
    ap.add_argument("--device-match", default=None)
    ap.add_argument("--device-index", type=int, default=None)
    ap.add_argument("--tile-pixels", type=int, default=DEFAULT_TILE)
    ap.add_argument("--spv-dir", type=Path, default=DEFAULT_SPV_DIR)
    ap.add_argument("--precision", choices=PRECISIONS, default="f64",
                    help="f64 is authoritative and gated; f32 is reported as error and never gated")
    args = ap.parse_args(argv)

    case = load_case(args.case_dir)
    ref = np.fromfile(args.case_dir / "quantiles.f64", dtype="<f8")
    if ref.size != case.p * 3:
        raise ValueError("quantiles.f64 size does not match P")
    ref = ref.reshape(case.p, 3)

    spv_name = "uncertainty.spv" if args.precision == "f64" else "uncertainty_f32.spv"
    spv = compile_variant(args.precision, args.spv_dir / spv_name)
    try:
        runner = UncertaintyRunner(spv, device_index=args.device_index, device_match=args.device_match,
                                   tile_pixels=args.tile_pixels, precision=args.precision)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        print(f"device: {runner.device_info['name']} precision={args.precision}")
        up = runner.upload(case)
        for k, v in runner.mem_report.items():
            print(f"memory: {k}: {v}")
        q = runner.query(case.z_a, case.z_b)
    finally:
        runner.close()
    if args.precision == "f32":
        err = error_report(q["out"], ref)
        print(
            f"case={args.case_dir.name} P={case.p} N={case.n} precision=f32 "
            f"max_abs_err={err['max_abs_err']:.3e} max_rel_err={err['max_rel_err']:.3e} "
            f"nan_pattern_mismatches={err['nan_pattern_mismatches']} "
            f"upload_s={up['upload_s']:.4f} dispatch_s={q['dispatch_s']:.4f} readback_s={q['readback_s']:.4f}"
        )
        return 0
    res = compare(q["out"], ref)
    print(
        f"case={args.case_dir.name} P={case.p} N={case.n} tiles={int(up['tiles'])} "
        f"upload_s={up['upload_s']:.4f} dispatch_s={q['dispatch_s']:.4f} readback_s={q['readback_s']:.4f} "
        f"nan_pixels={res['nan_pixels']} mismatches={res['mismatches']} max_abs_err={res['max_abs_err']:.3e}"
    )
    return 0 if res["mismatches"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
