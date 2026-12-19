//! The person's corrections of what the network heard, through a file of their own editor.
//!
//!     learn-review adopt  <store> <recordings>      older recordings (<date>/<time>.wav with .txt) come into the store
//!     learn-review export <store> <file> <n> [seed] a file of n phrases to listen to, fix and tick
//!     learn-review import <store> <file>            the ticked lines become corrected phrases
use cross_teaching::{review, store::Store};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map(String::as_str).unwrap_or_else(|| {
        eprintln!("learn-review adopt <store> <recordings> | export <store> <file> <n> [seed] | import <store> <file>");
        std::process::exit(2)
    });
    let store = Store::new(arg(1));
    match arg(0) {
        "adopt" => match review::adopt(&store, std::path::Path::new(arg(2))) {
            Ok(n) => println!("{n} phrases came, {} in the store", store.items().len()),
            Err(e) => fail(&e.to_string()),
        },
        "export" => {
            let n = arg(3).parse().unwrap_or_else(|_| fail("n is a number"));
            let seed = args.get(4).map_or(0, |s| s.parse().unwrap_or_else(|_| fail("seed is a number")));
            if std::path::Path::new(arg(2)).exists() {
                fail("the file is there already: import it or name another, a review is never overwritten");
            }
            std::fs::write(arg(2), review::export(&store, n, seed)).unwrap_or_else(|e| fail(&e.to_string()));
            println!("{}", arg(2));
        }
        "import" => {
            let text = std::fs::read_to_string(arg(2)).unwrap_or_else(|e| fail(&e.to_string()));
            let (taken, refused) = review::import(&store, &text);
            println!("{taken} phrases corrected, {} corrected in the store", store.items().iter().filter(|i| i.gold).count());
            for line in refused {
                println!("not taken: {line}");
            }
        }
        _ => {
            arg(99);
        }
    }
}

fn fail(why: &str) -> ! {
    eprintln!("{why}");
    std::process::exit(1)
}
