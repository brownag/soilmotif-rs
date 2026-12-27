#!/usr/bin/env python3
"""Vulkan compute harness for the XQL fixed-depth SOC stock parity experiment.

Compiles (or reuses) `stock.comp` as SPIR-V, dispatches one Vulkan compute pass per
batch via `ctypes` against `libvulkan.so.1`, times storage read, GPU upload, dispatch,
and download separately, and verifies parity against the Wave 1 CPU `.npz` exports
plus synthetic shallow-bedrock, empty-interval, zero-mass, and NaN cases.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SHADER = SCRIPT_DIR / "stock.comp"
DEFAULT_OUT_DIR = Path("/tmp/opencode/soilmotif-xql-stock")
DEFAULT_SPV = DEFAULT_OUT_DIR / "stock.spv"
TOL_REL = 1e-9

# --- Minimal Vulkan constants & structs (64-bit Linux LP64 ABI) ---
VK_SUCCESS = 0
VK_STRUCTURE_TYPE_APPLICATION_INFO = 0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2
VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3
VK_STRUCTURE_TYPE_SUBMIT_INFO = 4
VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5
VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8
VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12
VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16
VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18
VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29
VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32
VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34
VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35
VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39
VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40
VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42

VK_QUEUE_COMPUTE_BIT = 0x00000002
VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020
VK_SHARING_MODE_EXCLUSIVE = 0
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004
VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020
VK_PIPELINE_BIND_POINT_COMPUTE = 1
VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0
VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001
VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2
VK_WHOLE_SIZE = 0xFFFFFFFFFFFFFFFF
UINT64_MAX = 0xFFFFFFFFFFFFFFFF
LOCAL_SIZE_X = 64

VkHandle = ctypes.c_uint64
VkFlags = ctypes.c_uint32
VkBool32 = ctypes.c_uint32
VkDeviceSize = ctypes.c_uint64


class VkApplicationInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("pApplicationName", ctypes.c_char_p),
        ("applicationVersion", ctypes.c_uint32),
        ("pEngineName", ctypes.c_char_p),
        ("engineVersion", ctypes.c_uint32),
        ("apiVersion", ctypes.c_uint32),
    ]


class VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
    ]


class VkPhysicalDeviceLimits(ctypes.Structure):
    # Only total size matters for VkPhysicalDeviceProperties layout (504 bytes on LP64).
    _fields_ = [("_raw", ctypes.c_ubyte * 504)]


class VkPhysicalDeviceSparseProperties(ctypes.Structure):
    _fields_ = [("_raw", ctypes.c_uint32 * 5)]


class VkPhysicalDeviceProperties(ctypes.Structure):
    _fields_ = [
        ("apiVersion", ctypes.c_uint32),
        ("driverVersion", ctypes.c_uint32),
        ("vendorID", ctypes.c_uint32),
        ("deviceID", ctypes.c_uint32),
        ("deviceType", ctypes.c_int32),
        ("deviceName", ctypes.c_char * 256),
        ("pipelineCacheUUID", ctypes.c_ubyte * 16),
        ("limits", VkPhysicalDeviceLimits),
        ("sparseProperties", VkPhysicalDeviceSparseProperties),
    ]


class VkPhysicalDeviceFeatures(ctypes.Structure):
    # 55 VkBool32 fields in Vulkan 1.0 VkPhysicalDeviceFeatures.
    _fields_ = [
        ("robustBufferAccess", VkBool32),
        ("fullDrawIndexUint32", VkBool32),
        ("imageCubeArray", VkBool32),
        ("independentBlend", VkBool32),
        ("geometryShader", VkBool32),
        ("tessellationShader", VkBool32),
        ("sampleRateShading", VkBool32),
        ("dualSrcBlend", VkBool32),
        ("logicOp", VkBool32),
        ("multiDrawIndirect", VkBool32),
        ("drawIndirectFirstInstance", VkBool32),
        ("depthClamp", VkBool32),
        ("depthBiasClamp", VkBool32),
        ("fillModeNonSolid", VkBool32),
        ("depthBounds", VkBool32),
        ("wideLines", VkBool32),
        ("largePoints", VkBool32),
        ("alphaToOne", VkBool32),
        ("multiViewport", VkBool32),
        ("samplerAnisotropy", VkBool32),
        ("textureCompressionETC2", VkBool32),
        ("textureCompressionASTC_LDR", VkBool32),
        ("textureCompressionBC", VkBool32),
        ("occlusionQueryPrecise", VkBool32),
        ("pipelineStatisticsQuery", VkBool32),
        ("vertexPipelineStoresAndAtomics", VkBool32),
        ("fragmentStoresAndAtomics", VkBool32),
        ("shaderTessellationAndGeometryPointSize", VkBool32),
        ("shaderImageGatherExtended", VkBool32),
        ("shaderStorageImageExtendedFormats", VkBool32),
        ("shaderStorageImageMultisample", VkBool32),
        ("shaderStorageImageReadWithoutFormat", VkBool32),
        ("shaderStorageImageWriteWithoutFormat", VkBool32),
        ("shaderUniformBufferArrayDynamicIndexing", VkBool32),
        ("shaderSampledImageArrayDynamicIndexing", VkBool32),
        ("shaderStorageBufferArrayDynamicIndexing", VkBool32),
        ("shaderStorageImageArrayDynamicIndexing", VkBool32),
        ("shaderClipDistance", VkBool32),
        ("shaderCullDistance", VkBool32),
        ("shaderFloat64", VkBool32),
        ("shaderInt64", VkBool32),
        ("shaderInt16", VkBool32),
        ("shaderResourceResidency", VkBool32),
        ("shaderResourceMinLod", VkBool32),
        ("sparseBinding", VkBool32),
        ("sparseResidencyBuffer", VkBool32),
        ("sparseResidencyImage2D", VkBool32),
        ("sparseResidencyImage3D", VkBool32),
        ("sparseResidency2Samples", VkBool32),
        ("sparseResidency4Samples", VkBool32),
        ("sparseResidency8Samples", VkBool32),
        ("sparseResidency16Samples", VkBool32),
        ("sparseResidencyAliased", VkBool32),
        ("variableMultisampleRate", VkBool32),
        ("inheritedQueries", VkBool32),
    ]


class VkQueueFamilyProperties(ctypes.Structure):
    _fields_ = [
        ("queueFlags", VkFlags),
        ("queueCount", ctypes.c_uint32),
        ("timestampValidBits", ctypes.c_uint32),
        ("minImageTransferGranularity", ctypes.c_uint32 * 3),
    ]


class VkMemoryType(ctypes.Structure):
    _fields_ = [
        ("propertyFlags", VkFlags),
        ("heapIndex", ctypes.c_uint32),
    ]


class VkMemoryHeap(ctypes.Structure):
    _fields_ = [
        ("size", VkDeviceSize),
        ("flags", VkFlags),
    ]


class VkPhysicalDeviceMemoryProperties(ctypes.Structure):
    _fields_ = [
        ("memoryTypeCount", ctypes.c_uint32),
        ("memoryTypes", VkMemoryType * 32),
        ("memoryHeapCount", ctypes.c_uint32),
        ("memoryHeaps", VkMemoryHeap * 16),
    ]


class VkDeviceQueueCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("queueFamilyIndex", ctypes.c_uint32),
        ("queueCount", ctypes.c_uint32),
        ("pQueuePriorities", ctypes.POINTER(ctypes.c_float)),
    ]


class VkDeviceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("queueCreateInfoCount", ctypes.c_uint32),
        ("pQueueCreateInfos", ctypes.POINTER(VkDeviceQueueCreateInfo)),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
        ("pEnabledFeatures", ctypes.POINTER(VkPhysicalDeviceFeatures)),
    ]


class VkBufferCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("size", VkDeviceSize),
        ("usage", VkFlags),
        ("sharingMode", ctypes.c_int32),
        ("queueFamilyIndexCount", ctypes.c_uint32),
        ("pQueueFamilyIndices", ctypes.POINTER(ctypes.c_uint32)),
    ]


class VkMemoryRequirements(ctypes.Structure):
    _fields_ = [
        ("size", VkDeviceSize),
        ("alignment", VkDeviceSize),
        ("memoryTypeBits", ctypes.c_uint32),
    ]


class VkMemoryAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("allocationSize", VkDeviceSize),
        ("memoryTypeIndex", ctypes.c_uint32),
    ]


class VkShaderModuleCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("codeSize", ctypes.c_size_t),
        ("pCode", ctypes.c_void_p),
    ]


class VkDescriptorSetLayoutBinding(ctypes.Structure):
    _fields_ = [
        ("binding", ctypes.c_uint32),
        ("descriptorType", ctypes.c_int32),
        ("descriptorCount", ctypes.c_uint32),
        ("stageFlags", VkFlags),
        ("pImmutableSamplers", ctypes.c_void_p),
    ]


class VkDescriptorSetLayoutCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("bindingCount", ctypes.c_uint32),
        ("pBindings", ctypes.POINTER(VkDescriptorSetLayoutBinding)),
    ]


class VkPushConstantRange(ctypes.Structure):
    _fields_ = [
        ("stageFlags", VkFlags),
        ("offset", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
    ]


class VkPipelineLayoutCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("setLayoutCount", ctypes.c_uint32),
        ("pSetLayouts", ctypes.POINTER(VkHandle)),
        ("pushConstantRangeCount", ctypes.c_uint32),
        ("pPushConstantRanges", ctypes.POINTER(VkPushConstantRange)),
    ]


class VkPipelineShaderStageCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("stage", VkFlags),
        ("module", VkHandle),
        ("pName", ctypes.c_char_p),
        ("pSpecializationInfo", ctypes.c_void_p),
    ]


class VkComputePipelineCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("stage", VkPipelineShaderStageCreateInfo),
        ("layout", VkHandle),
        ("basePipelineHandle", VkHandle),
        ("basePipelineIndex", ctypes.c_int32),
    ]


class VkDescriptorPoolSize(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int32),
        ("descriptorCount", ctypes.c_uint32),
    ]


class VkDescriptorPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("maxSets", ctypes.c_uint32),
        ("poolSizeCount", ctypes.c_uint32),
        ("pPoolSizes", ctypes.POINTER(VkDescriptorPoolSize)),
    ]


class VkDescriptorSetAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("descriptorPool", VkHandle),
        ("descriptorSetCount", ctypes.c_uint32),
        ("pSetLayouts", ctypes.POINTER(VkHandle)),
    ]


class VkDescriptorBufferInfo(ctypes.Structure):
    _fields_ = [
        ("buffer", VkHandle),
        ("offset", VkDeviceSize),
        ("range", VkDeviceSize),
    ]


class VkWriteDescriptorSet(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("dstSet", VkHandle),
        ("dstBinding", ctypes.c_uint32),
        ("dstArrayElement", ctypes.c_uint32),
        ("descriptorCount", ctypes.c_uint32),
        ("descriptorType", ctypes.c_int32),
        ("pImageInfo", ctypes.c_void_p),
        ("pBufferInfo", ctypes.POINTER(VkDescriptorBufferInfo)),
        ("pTexelBufferView", ctypes.c_void_p),
    ]


class VkCommandPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("queueFamilyIndex", ctypes.c_uint32),
    ]


class VkCommandBufferAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("commandPool", VkHandle),
        ("level", ctypes.c_int32),
        ("commandBufferCount", ctypes.c_uint32),
    ]


class VkCommandBufferBeginInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
        ("pInheritanceInfo", ctypes.c_void_p),
    ]


class VkSubmitInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("waitSemaphoreCount", ctypes.c_uint32),
        ("pWaitSemaphores", ctypes.c_void_p),
        ("pWaitDstStageMask", ctypes.c_void_p),
        ("commandBufferCount", ctypes.c_uint32),
        ("pCommandBuffers", ctypes.POINTER(ctypes.c_void_p)),
        ("signalSemaphoreCount", ctypes.c_uint32),
        ("pSignalSemaphores", ctypes.c_void_p),
    ]


class VkFenceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", VkFlags),
    ]


def _check_vk(res: int, what: str) -> None:
    if res != VK_SUCCESS:
        raise RuntimeError(f"Vulkan call failed: {what} returned {res}")


def _vk_version_str(v: int) -> str:
    return f"{(v >> 22) & 0x7F}.{(v >> 12) & 0x3FF}.{v & 0xFFF}"


def compile_shader(shader_path: Path, spv_path: Path, force: bool = False) -> Path:
    if spv_path.is_file() and not force and spv_path.stat().st_mtime >= shader_path.stat().st_mtime:
        return spv_path
    spv_path.parent.mkdir(parents=True, exist_ok=True)
    glslc = shutil.which("glslc")
    glslang = shutil.which("glslangValidator")
    if glslc:
        cmd = [glslc, "--target-env=vulkan1.3", "-O", str(shader_path), "-o", str(spv_path)]
    elif glslang:
        cmd = [glslang, "-V", "--target-env", "vulkan1.3", "-o", str(spv_path), str(shader_path)]
    else:
        raise RuntimeError("Neither glslc nor glslangValidator found on PATH")
    subprocess.run(cmd, check=True)
    return spv_path


class VulkanStockRunner:
    """Minimal ctypes-based Vulkan compute runner for stock.spv."""

    def __init__(
        self,
        spv_path: Path,
        device_index: int | None = None,
        device_match: str | None = None,
    ) -> None:
        lib_name = ctypes.util.find_library("vulkan") or "libvulkan.so.1"
        self.lib = ctypes.CDLL(lib_name)

        # Create instance
        app = VkApplicationInfo(
            sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pApplicationName=b"soilmotif-xql-stock",
            applicationVersion=1,
            pEngineName=b"none",
            engineVersion=0,
            apiVersion=(1 << 22) | (3 << 12),
        )
        ici = VkInstanceCreateInfo(
            sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pApplicationInfo=ctypes.pointer(app),
        )
        self.instance = ctypes.c_void_p()
        _check_vk(self.lib.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(self.instance)), "vkCreateInstance")

        # Enumerate physical devices
        count = ctypes.c_uint32(0)
        _check_vk(self.lib.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(count), None), "vkEnumeratePhysicalDevices(count)")
        if count.value == 0:
            raise RuntimeError("No Vulkan physical devices found")
        devs = (ctypes.c_void_p * count.value)()
        _check_vk(self.lib.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(count), devs), "vkEnumeratePhysicalDevices")

        self.devices_info: list[dict[str, Any]] = []
        chosen_idx = None
        for i in range(count.value):
            props = VkPhysicalDeviceProperties()
            self.lib.vkGetPhysicalDeviceProperties(ctypes.c_void_p(devs[i]), ctypes.byref(props))
            feats = VkPhysicalDeviceFeatures()
            self.lib.vkGetPhysicalDeviceFeatures(ctypes.c_void_p(devs[i]), ctypes.byref(feats))
            name = props.deviceName.decode("utf-8", errors="replace")
            info = {
                "index": i,
                "name": name,
                "vendor_id": hex(props.vendorID),
                "device_id": hex(props.deviceID),
                "device_type": int(props.deviceType),
                "api_version": _vk_version_str(props.apiVersion),
                "shader_float64": bool(feats.shaderFloat64),
            }
            self.devices_info.append(info)
            if device_match and device_match.lower() in name.lower():
                chosen_idx = i

        if device_index is not None:
            chosen_idx = device_index
        elif chosen_idx is None:
            # Prefer discrete GPU (e.g., R9700) with shaderFloat64.
            for info in self.devices_info:
                if info["device_type"] == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU and info["shader_float64"]:
                    chosen_idx = info["index"]
                    break
            if chosen_idx is None:
                chosen_idx = 0

        if not (0 <= chosen_idx < count.value):
            raise RuntimeError(f"Invalid device index {chosen_idx} (available: {count.value})")
        self.phys_dev = ctypes.c_void_p(devs[chosen_idx])
        self.device_info = self.devices_info[chosen_idx]
        if not self.device_info["shader_float64"]:
            raise RuntimeError(f"Selected device {self.device_info['name']} lacks shaderFloat64")

        # Find compute queue family
        qf_count = ctypes.c_uint32(0)
        self.lib.vkGetPhysicalDeviceQueueFamilyProperties(self.phys_dev, ctypes.byref(qf_count), None)
        qfs = (VkQueueFamilyProperties * qf_count.value)()
        self.lib.vkGetPhysicalDeviceQueueFamilyProperties(self.phys_dev, ctypes.byref(qf_count), qfs)
        self.queue_family = next(
            (i for i in range(qf_count.value) if qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT),
            None,
        )
        if self.queue_family is None:
            raise RuntimeError("No compute queue family found")

        # Memory properties
        self.mem_props = VkPhysicalDeviceMemoryProperties()
        self.lib.vkGetPhysicalDeviceMemoryProperties(self.phys_dev, ctypes.byref(self.mem_props))

        # Logical device with shaderFloat64 enabled
        prio = ctypes.c_float(1.0)
        qci = VkDeviceQueueCreateInfo(
            sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=self.queue_family,
            queueCount=1,
            pQueuePriorities=ctypes.pointer(prio),
        )
        enabled_feats = VkPhysicalDeviceFeatures()
        enabled_feats.shaderFloat64 = 1
        dci = VkDeviceCreateInfo(
            sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            queueCreateInfoCount=1,
            pQueueCreateInfos=ctypes.pointer(qci),
            pEnabledFeatures=ctypes.pointer(enabled_feats),
        )
        self.device = ctypes.c_void_p()
        _check_vk(self.lib.vkCreateDevice(self.phys_dev, ctypes.byref(dci), None, ctypes.byref(self.device)), "vkCreateDevice")

        self.queue = ctypes.c_void_p()
        self.lib.vkGetDeviceQueue(self.device, self.queue_family, 0, ctypes.byref(self.queue))

        # Shader module
        code = spv_path.read_bytes()
        code_buf = ctypes.create_string_buffer(code, len(code))
        smci = VkShaderModuleCreateInfo(
            sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code),
            pCode=ctypes.cast(code_buf, ctypes.c_void_p),
        )
        self.shader_module = VkHandle()
        _check_vk(self.lib.vkCreateShaderModule(self.device, ctypes.byref(smci), None, ctypes.byref(self.shader_module)), "vkCreateShaderModule")

        # Descriptor set layout: 8 storage buffers (bindings 0..7)
        bindings = (VkDescriptorSetLayoutBinding * 8)()
        for b in range(8):
            bindings[b] = VkDescriptorSetLayoutBinding(
                binding=b,
                descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1,
                stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,
            )
        dslci = VkDescriptorSetLayoutCreateInfo(
            sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=8,
            pBindings=bindings,
        )
        self.ds_layout = VkHandle()
        _check_vk(self.lib.vkCreateDescriptorSetLayout(self.device, ctypes.byref(dslci), None, ctypes.byref(self.ds_layout)), "vkCreateDescriptorSetLayout")

        # Pipeline layout with push constants: uint n, uint h, double z_a, double z_b, double eps (32 bytes)
        pcr = VkPushConstantRange(stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=32)
        plci = VkPipelineLayoutCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1,
            pSetLayouts=ctypes.pointer(self.ds_layout),
            pushConstantRangeCount=1,
            pPushConstantRanges=ctypes.pointer(pcr),
        )
        self.pipe_layout = VkHandle()
        _check_vk(self.lib.vkCreatePipelineLayout(self.device, ctypes.byref(plci), None, ctypes.byref(self.pipe_layout)), "vkCreatePipelineLayout")

        # Compute pipeline
        stage = VkPipelineShaderStageCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=VK_SHADER_STAGE_COMPUTE_BIT,
            module=self.shader_module,
            pName=b"main",
        )
        cpci = VkComputePipelineCreateInfo(
            sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=stage,
            layout=self.pipe_layout,
        )
        self.pipeline = VkHandle()
        _check_vk(
            self.lib.vkCreateComputePipelines(self.device, VkHandle(0), 1, ctypes.byref(cpci), None, ctypes.byref(self.pipeline)),
            "vkCreateComputePipelines",
        )

        # Descriptor pool
        dps = VkDescriptorPoolSize(type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=8)
        dpci = VkDescriptorPoolCreateInfo(
            sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            maxSets=1,
            poolSizeCount=1,
            pPoolSizes=ctypes.pointer(dps),
        )
        self.desc_pool = VkHandle()
        _check_vk(self.lib.vkCreateDescriptorPool(self.device, ctypes.byref(dpci), None, ctypes.byref(self.desc_pool)), "vkCreateDescriptorPool")

        dsai = VkDescriptorSetAllocateInfo(
            sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=self.desc_pool,
            descriptorSetCount=1,
            pSetLayouts=ctypes.pointer(self.ds_layout),
        )
        self.desc_set = VkHandle()
        _check_vk(self.lib.vkAllocateDescriptorSets(self.device, ctypes.byref(dsai), ctypes.byref(self.desc_set)), "vkAllocateDescriptorSets")

        # Command pool & buffer
        cp_ci = VkCommandPoolCreateInfo(
            sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.queue_family,
            flags=0x2,  # VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
        )
        self.cmd_pool = VkHandle()
        _check_vk(self.lib.vkCreateCommandPool(self.device, ctypes.byref(cp_ci), None, ctypes.byref(self.cmd_pool)), "vkCreateCommandPool")

        cbai = VkCommandBufferAllocateInfo(
            sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=self.cmd_pool,
            level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1,
        )
        self.cmd_buf = ctypes.c_void_p()
        _check_vk(self.lib.vkAllocateCommandBuffers(self.device, ctypes.byref(cbai), ctypes.byref(self.cmd_buf)), "vkAllocateCommandBuffers")

    def _find_mem_type(self, type_bits: int, props: int) -> int:
        for i in range(self.mem_props.memoryTypeCount):
            if (type_bits & (1 << i)) and (self.mem_props.memoryTypes[i].propertyFlags & props) == props:
                return i
        raise RuntimeError(f"No suitable Vulkan memory type (bits={type_bits:#x}, props={props:#x})")

    def _create_buffer(self, nbytes: int) -> tuple[VkHandle, VkHandle]:
        bci = VkBufferCreateInfo(
            sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            size=max(nbytes, 8),
            usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharingMode=VK_SHARING_MODE_EXCLUSIVE,
        )
        buf = VkHandle()
        _check_vk(self.lib.vkCreateBuffer(self.device, ctypes.byref(bci), None, ctypes.byref(buf)), "vkCreateBuffer")
        req = VkMemoryRequirements()
        self.lib.vkGetBufferMemoryRequirements(self.device, buf, ctypes.byref(req))
        mt = self._find_mem_type(
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
        mai = VkMemoryAllocateInfo(
            sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            allocationSize=req.size,
            memoryTypeIndex=mt,
        )
        mem = VkHandle()
        _check_vk(self.lib.vkAllocateMemory(self.device, ctypes.byref(mai), None, ctypes.byref(mem)), "vkAllocateMemory")
        _check_vk(self.lib.vkBindBufferMemory(self.device, buf, mem, VkDeviceSize(0)), "vkBindBufferMemory")
        return buf, mem

    def run_batch(
        self,
        bz: np.ndarray,
        bm: np.ndarray,
        c0: np.ndarray,
        c1: np.ndarray,
        c2: np.ndarray,
        z_a: float,
        z_b: float,
        eps: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        h = int(c0.shape[0])
        n = int(c0.size // h)
        inputs = [
            np.ascontiguousarray(bz, dtype=np.float64).ravel(),
            np.ascontiguousarray(bm, dtype=np.float64).ravel(),
            np.ascontiguousarray(c0, dtype=np.float64).ravel(),
            np.ascontiguousarray(c1, dtype=np.float64).ravel(),
            np.ascontiguousarray(c2, dtype=np.float64).ravel(),
        ]
        out_bytes = n * 8
        bufs: list[tuple[VkHandle, VkHandle]] = []
        for arr in inputs:
            bufs.append(self._create_buffer(arr.nbytes))
        for _ in range(3):
            bufs.append(self._create_buffer(out_bytes))

        try:
            # --- Timed upload ---
            t_up0 = time.perf_counter()
            for (buf, mem), arr in zip(bufs[:5], inputs):
                ptr = ctypes.c_void_p()
                _check_vk(self.lib.vkMapMemory(self.device, mem, VkDeviceSize(0), VkDeviceSize(arr.nbytes), 0, ctypes.byref(ptr)), "vkMapMemory(upload)")
                ctypes.memmove(ptr, arr.ctypes.data, arr.nbytes)
                self.lib.vkUnmapMemory(self.device, mem)
            upload_s = time.perf_counter() - t_up0

            # Update descriptors
            buf_infos = (VkDescriptorBufferInfo * 8)()
            writes = (VkWriteDescriptorSet * 8)()
            for i, (buf, _mem) in enumerate(bufs):
                buf_infos[i] = VkDescriptorBufferInfo(buffer=buf, offset=0, range=VK_WHOLE_SIZE)
                writes[i] = VkWriteDescriptorSet(
                    sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=self.desc_set,
                    dstBinding=i,
                    descriptorCount=1,
                    descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=ctypes.pointer(buf_infos[i]),
                )
            self.lib.vkUpdateDescriptorSets(self.device, 8, writes, 0, None)

            # Record command buffer
            self.lib.vkResetCommandBuffer(self.cmd_buf, 0)
            cbi = VkCommandBufferBeginInfo(
                sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            )
            _check_vk(self.lib.vkBeginCommandBuffer(self.cmd_buf, ctypes.byref(cbi)), "vkBeginCommandBuffer")
            self.lib.vkCmdBindPipeline(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline)
            self.lib.vkCmdBindDescriptorSets(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipe_layout,
                0,
                1,
                ctypes.byref(self.desc_set),
                0,
                None,
            )
            pc = struct.pack("<IIddd", n, h, float(z_a), float(z_b), float(eps))
            pc_buf = ctypes.create_string_buffer(pc, len(pc))
            self.lib.vkCmdPushConstants(self.cmd_buf, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, len(pc), pc_buf)
            groups = (n + LOCAL_SIZE_X - 1) // LOCAL_SIZE_X
            self.lib.vkCmdDispatch(self.cmd_buf, groups, 1, 1)
            _check_vk(self.lib.vkEndCommandBuffer(self.cmd_buf), "vkEndCommandBuffer")

            # --- Timed dispatch ---
            fci = VkFenceCreateInfo(sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
            fence = VkHandle()
            _check_vk(self.lib.vkCreateFence(self.device, ctypes.byref(fci), None, ctypes.byref(fence)), "vkCreateFence")
            si = VkSubmitInfo(
                sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
                commandBufferCount=1,
                pCommandBuffers=ctypes.pointer(self.cmd_buf),
            )
            t_d0 = time.perf_counter()
            _check_vk(self.lib.vkQueueSubmit(self.queue, 1, ctypes.byref(si), fence), "vkQueueSubmit")
            _check_vk(self.lib.vkWaitForFences(self.device, 1, ctypes.byref(fence), 1, UINT64_MAX), "vkWaitForFences")
            dispatch_s = time.perf_counter() - t_d0
            self.lib.vkDestroyFence(self.device, fence, None)

            # --- Timed download ---
            t_dn0 = time.perf_counter()
            outs: list[np.ndarray] = []
            for _buf, mem in bufs[5:]:
                arr = np.empty(n, dtype=np.float64)
                ptr = ctypes.c_void_p()
                _check_vk(self.lib.vkMapMemory(self.device, mem, VkDeviceSize(0), VkDeviceSize(out_bytes), 0, ctypes.byref(ptr)), "vkMapMemory(download)")
                ctypes.memmove(arr.ctypes.data, ptr, out_bytes)
                self.lib.vkUnmapMemory(self.device, mem)
                outs.append(arr)
            download_s = time.perf_counter() - t_dn0

            return outs[0], outs[1], outs[2], {
                "upload_s": upload_s,
                "dispatch_s": dispatch_s,
                "download_s": download_s,
            }
        finally:
            for buf, mem in bufs:
                self.lib.vkDestroyBuffer(self.device, buf, None)
                self.lib.vkFreeMemory(self.device, mem, None)

    def close(self) -> None:
        self.lib.vkDeviceWaitIdle(self.device)
        self.lib.vkDestroyCommandPool(self.device, self.cmd_pool, None)
        self.lib.vkDestroyDescriptorPool(self.device, self.desc_pool, None)
        self.lib.vkDestroyPipeline(self.device, self.pipeline, None)
        self.lib.vkDestroyPipelineLayout(self.device, self.pipe_layout, None)
        self.lib.vkDestroyDescriptorSetLayout(self.device, self.ds_layout, None)
        self.lib.vkDestroyShaderModule(self.device, self.shader_module, None)
        self.lib.vkDestroyDevice(self.device, None)
        self.lib.vkDestroyInstance(self.instance, None)


def build_edges(boundary_z: np.ndarray, boundary_m: np.ndarray, z_max: np.ndarray, m_max: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assemble (h+1, ny, nx) edge arrays with 0.0 top edge and z_max/m_max bottom edge."""
    ny, nx = z_max.shape
    zeros = np.zeros((1, ny, nx), dtype=np.float64)
    bz = np.concatenate([zeros, boundary_z.astype(np.float64), z_max[None, :, :].astype(np.float64)], axis=0)
    bm = np.concatenate([zeros, boundary_m.astype(np.float64), m_max[None, :, :].astype(np.float64)], axis=0)
    return bz, bm


def compare_arrays(got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    g = got.ravel()
    r = ref.ravel()
    if g.shape != r.shape:
        raise ValueError(f"shape mismatch: {g.shape} vs {r.shape}")
    nan_g = np.isnan(g)
    nan_r = np.isnan(r)
    nan_mismatch = int(np.sum(nan_g != nan_r))
    both_fin = ~(nan_g | nan_r)
    if np.any(both_fin):
        diff = np.abs(g[both_fin] - r[both_fin])
        tol = TOL_REL * np.maximum(1.0, np.abs(r[both_fin]))
        val_mismatch = int(np.sum(diff > tol))
        max_abs = float(np.max(diff))
        max_rel = float(np.max(diff / np.maximum(1.0, np.abs(r[both_fin]))))
    else:
        val_mismatch = 0
        max_abs = 0.0
        max_rel = 0.0
    return {
        "nan_mismatch": nan_mismatch,
        "val_mismatch": val_mismatch,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "mismatches": nan_mismatch + val_mismatch,
    }


def cpu_ref_stock(bz: np.ndarray, bm: np.ndarray, c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, z_a: float, z_b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimal scalar CPU reference matching stock.comp for synthetic edge-case tests."""
    h, n = c0.shape
    stock = np.full(n, np.nan, dtype=np.float64)
    mass = np.full(n, np.nan, dtype=np.float64)
    depth = np.full(n, np.nan, dtype=np.float64)
    for p in range(n):
        valid = np.isfinite(bz[0, p]) and np.isfinite(bm[0, p]) and np.isfinite(z_a) and np.isfinite(z_b)
        for j in range(h):
            dm = bm[j + 1, p] - bm[j, p]
            if (
                not np.isfinite(dm)
                or dm < 0.0
                or not np.isfinite(bz[j + 1, p])
                or bz[j + 1, p] < bz[j, p]
                or (bz[j + 1, p] == bz[j, p] and dm != 0.0)
                or not np.isfinite(c0[j, p])
                or not np.isfinite(c1[j, p])
                or not np.isfinite(c2[j, p])
            ):
                valid = False
                break
        if not valid:
            continue

        def d2m(z: float) -> float:
            q = min(max(z, 0.0), float(bz[h, p]))
            acc = 0.0
            for j in range(h):
                t = float(bz[j + 1, p] - bz[j, p])
                dm = float(bm[j + 1, p] - bm[j, p])
                if t > 0.0:
                    f = min(max((q - float(bz[j, p])) / t, 0.0), 1.0)
                    acc += f * dm
            return acc

        ma = d2m(z_a)
        mb = d2m(z_b)
        total = 0.0
        for j in range(h):
            top = float(bm[j, p])
            bot = float(bm[j + 1, p])
            s = max(ma, top)
            e = min(mb, bot)
            if e > s:
                k0, k1, k2 = float(c0[j, p]), float(c1[j, p]), float(c2[j, p])
                lo = s - top
                w = e - s
                at_lo = (k2 * lo + k1) * lo + k0
                slope = k1 + 2.0 * k2 * lo
                total += w * (at_lo + w * (slope * 0.5 + w * k2 / 3.0))
        upper = min(max(mb, 0.0), float(bm[h, p]))
        stock[p] = 0.1 * total
        mass[p] = max(0.0, upper - max(0.0, ma))
        q = min(max(upper, 0.0), sum(float(bm[j + 1, p] - bm[j, p]) for j in range(h)))
        top_m = 0.0
        d = 0.0
        for j in range(h):
            dm = float(bm[j + 1, p] - bm[j, p])
            if dm > 0.0:
                f = min(max((q - top_m) / dm, 0.0), 1.0)
            else:
                f = 1.0 if q > top_m else 0.0
            d += float(bz[j + 1, p] - bz[j, p]) * f
            top_m += dm
        depth[p] = d
    return stock, mass, depth


def run_synthetic_tests(runner: VulkanStockRunner) -> dict[str, Any]:
    # 5 synthetic profiles with h=2:
    # 0: shallow bedrock (z_max=15 < z_b=30)
    # 1: normal profile (z_max=40)
    # 2: zero-mass profile (m_max=0)
    # 3: NaN m_max
    # 4: NaN soc_c0
    bz = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [10.0, 15.0, 10.0, 10.0, 10.0],
        [15.0, 40.0, 20.0, 30.0, 30.0],
    ], dtype=np.float64)
    bm = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [12.0, 18.0, 0.0, 12.0, 12.0],
        [19.0, 50.0, 0.0, np.nan, 35.0],
    ], dtype=np.float64)
    c0 = np.array([
        [20.0, 30.0, 15.0, 20.0, np.nan],
        [10.0, 12.0, 5.0, 10.0, 10.0],
    ], dtype=np.float64)
    c1 = np.array([
        [-0.5, -0.4, 0.0, 0.0, 0.0],
        [-0.1, -0.2, 0.0, 0.0, 0.0],
    ], dtype=np.float64)
    c2 = np.array([
        [0.01, 0.02, 0.0, 0.0, 0.0],
        [0.00, 0.01, 0.0, 0.0, 0.0],
    ], dtype=np.float64)

    cases = {
        "shallow_and_edge": (0.0, 30.0),
        "empty_equal": (30.0, 30.0),
        "empty_reversed": (35.0, 20.0),
    }
    results: dict[str, Any] = {}
    for name, (za, zb) in cases.items():
        gs, gm, gd, timings = runner.run_batch(bz, bm, c0, c1, c2, za, zb)
        rs, rm, rd = cpu_ref_stock(bz, bm, c0, c1, c2, za, zb)
        results[name] = {
            "z_a": za,
            "z_b": zb,
            "stock": compare_arrays(gs, rs),
            "mass": compare_arrays(gm, rm),
            "depth": compare_arrays(gd, rd),
            "timings": timings,
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", type=Path, nargs="+", default=None, help="Wave 1 .npz files to verify (default: narrow.npz full.npz in --out-dir).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Scratch/output directory (default: /tmp/opencode/soilmotif-xql-stock).")
    ap.add_argument("--shader", type=Path, default=DEFAULT_SHADER, help="GLSL compute shader path.")
    ap.add_argument("--spv", type=Path, default=DEFAULT_SPV, help="Compiled SPIR-V output path.")
    ap.add_argument("--device-index", type=int, default=None, help="Explicit Vulkan physical device index.")
    ap.add_argument("--device-match", type=str, default=None, help="Case-insensitive substring match for Vulkan device name.")
    ap.add_argument("--z-a", type=float, default=0.0, help="Upper depth bound in cm (default: 0.0).")
    ap.add_argument("--z-b", type=float, default=30.0, help="Lower depth bound in cm (default: 30.0).")
    ap.add_argument("--skip-synthetic", action="store_true", help="Skip synthetic edge-case parity checks.")
    ap.add_argument("--compile-only", action="store_true", help="Compile shader to SPIR-V and exit.")
    args = ap.parse_args()

    spv_path = compile_shader(args.shader, args.spv)
    if args.compile_only:
        print(f"OK: compiled {spv_path}")
        return 0

    npz_files = args.npz or [args.out_dir / "narrow.npz", args.out_dir / "full.npz"]
    runner = VulkanStockRunner(spv_path, device_index=args.device_index, device_match=args.device_match)
    try:
        report: dict[str, Any] = {
            "host": {
                "node": platform.node(),
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "numpy": np.__version__,
            },
            "device": runner.device_info,
            "all_devices": runner.devices_info,
            "shader": str(args.shader),
            "spv": str(spv_path),
            "tolerance": f"abs(a - b) <= {TOL_REL} * max(1.0, abs(b)); exact NaN match",
            "batches": {},
        }

        total_mismatches = 0
        for path in npz_files:
            t_r0 = time.perf_counter()
            d = np.load(path)
            y = d["y"]
            x = d["x"]
            z_max = d["z_max"]
            m_max = d["m_max"]
            boundary_z = d["boundary_z"]
            boundary_m = d["boundary_m"]
            c0 = d["soc_c0"]
            c1 = d["soc_c1"]
            c2 = d["soc_c2"]
            nodata_mask = d["nodata_mask"]
            ref_stock = d["soc_stock_mg_ha"]
            ref_mass = d["fine_earth_mass_g_cm2"]
            ref_depth = d["equiv_depth_cm"]
            storage_read_s = time.perf_counter() - t_r0

            # Verify coordinate/mask contract.
            assert y.ndim == 1 and x.ndim == 1
            assert np.all(np.diff(y) < 0), "y must be descending"
            assert np.all(np.diff(x) > 0), "x must be ascending"
            assert ref_stock.shape == (len(y), len(x))
            assert np.array_equal(nodata_mask, ~(np.isfinite(z_max) & np.isfinite(m_max)))

            bz, bm = build_edges(boundary_z, boundary_m, z_max, m_max)
            h = c0.shape[0]
            n = z_max.size
            gs, gm, gd, timings = runner.run_batch(
                bz.reshape(h + 1, n),
                bm.reshape(h + 1, n),
                c0.reshape(h, n),
                c1.reshape(h, n),
                c2.reshape(h, n),
                args.z_a,
                args.z_b,
            )
            cs = compare_arrays(gs, ref_stock)
            cm = compare_arrays(gm, ref_mass)
            cd = compare_arrays(gd, ref_depth)
            nodata_all_nan = bool(np.all(np.isnan(gs.reshape(z_max.shape)[nodata_mask])))
            batch_mismatches = cs["mismatches"] + cm["mismatches"] + cd["mismatches"] + (0 if nodata_all_nan else 1)
            total_mismatches += batch_mismatches

            report["batches"][path.stem] = {
                "npz": str(path),
                "shape_yx": list(z_max.shape),
                "pixels": int(n),
                "nodata_all_nan": nodata_all_nan,
                "storage_read_s": storage_read_s,
                **timings,
                "stock": cs,
                "mass": cm,
                "depth": cd,
            }
            print(
                f"{path.stem}: n={n} mismatches={batch_mismatches} "
                f"max_rel_stock={cs['max_rel_err']:.2e} "
                f"read={storage_read_s*1000:.2f}ms up={timings['upload_s']*1000:.2f}ms "
                f"disp={timings['dispatch_s']*1000:.2f}ms down={timings['download_s']*1000:.2f}ms"
            )

        if not args.skip_synthetic:
            syn = run_synthetic_tests(runner)
            report["synthetic"] = syn
            for sname, sres in syn.items():
                sm = sres["stock"]["mismatches"] + sres["mass"]["mismatches"] + sres["depth"]["mismatches"]
                total_mismatches += sm
                print(
                    f"synthetic/{sname}: mismatches={sm} "
                    f"max_rel_stock={sres['stock']['max_rel_err']:.2e}"
                )

        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_json = args.out_dir / "gpu_parity.json"
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"device: {runner.device_info['name']} ({runner.device_info['device_id']})")
        print(f"report: {out_json}")
        return 0 if total_mismatches == 0 else 1
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
