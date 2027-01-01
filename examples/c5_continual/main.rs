//! CPU-only experiment. The integration test runs the same study against
//! Cargo's real auralis binary and also exercises the decision rules.
mod ledger;
mod metrics;
mod recall;
mod selection;
mod study;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [cmd, dir, name] if cmd == "lookup" => {
            let name = name.to_str().ok_or("expected a UTF-8 name")?;
            println!("{}", study::lookup(std::path::Path::new(dir), name)?);
            Ok(())
        }
        [binary, dir] if binary != "lookup" => {
            study::run(std::path::Path::new(binary), std::path::Path::new(dir))
        }
        _ => Err("usage: c5_continual PATH_TO_AURALIS NEW_DIRECTORY | lookup SEED_DIRECTORY NAME".into()),
    }
}
