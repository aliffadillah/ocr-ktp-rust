//! Parsing and validating the text the OCR reads from the fields of a KTP.
//!
//! `port::text` holds the functions; `port` wraps them in the shapes of `cases.jsonl`,
//! which keeps what the Python original returned for 6,647 inputs.

pub mod port;
