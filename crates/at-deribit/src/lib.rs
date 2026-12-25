//! Forward, self-archiving recorder of Deribit BTC / ETH options (public websocket + REST, no keys).
//!
//! Output (never the lake, never config/schema.yaml): `data/research/deribit_rec/`
//!   `trades/YYYY-MM-DD/<CUR>_<HH>.parquet`  every option print (exchange + local receive time)
//!   `tob/YYYY-MM-DD/<CUR>_<HH>.parquet`     1-minute top-of-book snapshot of every live option
//!   `fwd/YYYY-MM-DD/<CUR>_<HH>.parquet`     1-minute per-expiry forward / underlying
//!   `gaps.jsonl`, `status.json`
//! Run: `atx deribit-rec` (desk_start.sh `deribit_rec`, from the bin/atx-deribit-rec.exe copy).

pub mod parse;
pub mod rec;
pub mod store;

pub use rec::{RecCfg, run};
