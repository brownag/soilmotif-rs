//! CPU f64 oracle for per-pixel stock quantiles from `soilmotif.draws.v1` cases.
//!
//! Usage: `uncertainty-quantiles-cpu oracle <case-dir>` writes `<case-dir>/quantiles.f64`.

mod oracle;

use std::env;
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 || args[1] != "oracle" {
        eprintln!("usage: uncertainty-quantiles-cpu oracle <case-dir>");
        return ExitCode::from(2);
    }
    match oracle::run(Path::new(&args[2])) {
        Ok(summary) => {
            println!("{summary}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
