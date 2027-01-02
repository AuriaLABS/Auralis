//! CPU-only experiment. The integration test runs the same study against
//! Cargo's real auralis binary and also exercises the decision rules.
mod hybrid;
mod ledger;
mod metrics;
mod recall;
mod rehearsal;
mod selection;
mod session;
mod study;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [cmd, dir, name] if cmd == "lookup" || cmd == "ask" => {
            let name = name.to_str().ok_or("expected a UTF-8 name")?;
            let dir = std::path::Path::new(dir);
            let result = if cmd == "ask" {
                study::ask(dir, name)?
            } else {
                study::lookup(dir, name)?
            };
            println!("{result}");
            Ok(())
        }
        [binary, dir] if binary != "lookup" && binary != "ask" => {
            study::run(std::path::Path::new(binary), std::path::Path::new(dir))
        }
        _ => Err("usage: c5_continual PATH_TO_AURALIS NEW_DIRECTORY | (lookup|ask) SEED_DIRECTORY NAME".into()),
    }
}
