//! Measures how long it takes to build all state tries from scratch, from the
//! flat state at the latest block of a pathfinder database.
//!
//! This estimates the cost of the planned switch of the state commitment to
//! Blake: at the first Blake block N, a node needs Blake tries for the state at
//! N-1. Nothing on chain commits to that root, so the node has to build the
//! tries itself from its flat state.
//!
//! Two hash schemes are supported:
//!
//! - `legacy`: today's scheme (Pedersen storage and contracts tries, Poseidon
//!   classes trie and global root). The computed root must equal the
//!   `state_commitment` in the latest block header, which validates the tool.
//! - `blake2s`: every trie node, the contract leaf and the global root use
//!   Blake2s, and storage leaves are shuffled (see [Blake2s]).
//!
//! Each run prints a report and appends it to `blake_rebuild_results` in the
//! current working directory.
//!
//! Usage:
//! `cargo run --release -p pathfinder --example blake_trie_rebuild --
//! <db.sqlite> <legacy|blake2s> [out.sqlite]`
//!
//! The source database is opened read-only. If `out.sqlite` is given, it must
//! not exist yet; all trie nodes are written to it, to also measure the cost
//! of persisting them. Set `RAYON_NUM_THREADS` to limit the number of threads.

use std::io::Write as _;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Context;
use bitvec::prelude::{BitVec, Msb0};
use pathfinder_common::hash::{FeltHash, PedersenHash, PoseidonHash};
use pathfinder_common::{
    calculate_class_commitment_leaf_hash,
    felt_bytes,
    BlockNumber,
    CasmHash,
    ClassCommitment,
    ClassHash,
    ContractAddress,
    ContractNonce,
    ContractRoot,
    StarknetVersion,
    StateCommitment,
    StorageCommitment,
};
use pathfinder_crypto::Felt;
use pathfinder_merkle_tree::contract_state::calculate_contract_state_hash;
use pathfinder_merkle_tree::tree::MerkleTree;
use pathfinder_storage::{StoredNode, TrieStorageIndex, TrieUpdate};
use rayon::prelude::*;
use starknet_types_core::felt::Felt as CoreFelt;
use starknet_types_core::hash::{Blake2Felt252, StarkHash};

const RESULTS_FILE: &str = "blake_rebuild_results";

fn main() -> anyhow::Result<()> {
    const USAGE: &str = "Usage: blake_trie_rebuild <db.sqlite> <legacy|blake2s> [out.sqlite]";
    let mut args = std::env::args().skip(1);
    let db = PathBuf::from(args.next().context(USAGE)?);
    let scheme = args.next().context(USAGE)?;
    let out = args.next().map(PathBuf::from);

    let report = match scheme.as_str() {
        "legacy" => rebuild::<Legacy>(&db, out.as_deref())?,
        "blake2s" => rebuild::<Blake2s>(&db, out.as_deref())?,
        _ => anyhow::bail!(USAGE),
    };

    let text = report.to_markdown();
    println!("{text}");

    let results_path = std::env::current_dir()?.join(RESULTS_FILE);
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&results_path)
        .and_then(|mut file| writeln!(file, "{text}"))
        .with_context(|| format!("Appending to {}", results_path.display()))?;
    println!("Results appended to {}", results_path.display());

    Ok(())
}

// ---------------------------------------------------------------------------
// Hash schemes
// ---------------------------------------------------------------------------

/// Everything that differs between today's state commitment and the Blake one.
trait Scheme {
    const NAME: &'static str;
    /// Node hash of the storage tries and of the contracts trie.
    type StorageHash: FeltHash;
    /// Node hash of the classes trie.
    type ClassHash: FeltHash;
    /// Path of the leaf for storage key `key` in a storage trie.
    fn storage_leaf_path(key: Felt) -> BitVec<u8, Msb0>;
    /// Leaf of the contracts trie.
    fn contract_leaf(class_hash: Felt, storage_root: Felt, nonce: Felt) -> Felt;
    /// Global state root.
    fn state_root(storage_root: Felt, class_root: Felt, version: StarknetVersion) -> Felt;
}

/// Today's scheme.
struct Legacy;

impl Scheme for Legacy {
    const NAME: &'static str = "legacy";
    type StorageHash = PedersenHash;
    type ClassHash = PoseidonHash;

    fn storage_leaf_path(key: Felt) -> BitVec<u8, Msb0> {
        key.view_bits().to_bitvec()
    }

    fn contract_leaf(class_hash: Felt, storage_root: Felt, nonce: Felt) -> Felt {
        calculate_contract_state_hash(
            ClassHash(class_hash),
            ContractRoot(storage_root),
            ContractNonce(nonce),
        )
        .0
    }

    fn state_root(storage_root: Felt, class_root: Felt, version: StarknetVersion) -> Felt {
        StateCommitment::calculate(
            StorageCommitment(storage_root),
            ClassCommitment(class_root),
            version,
        )
        .0
    }
}

/// The Blake scheme, as far as it is known.
///
/// The exact encodings are not decided yet, so these are assumptions. None of
/// them changes the number of hash calls or the amount of I/O:
/// - trie nodes use the same layout as today, with Blake2s instead of
///   Pedersen/Poseidon (edge node = `H(child, path) + length`);
/// - contract leaf = `Blake2s([class_hash, storage_root, nonce, 0])`;
/// - global root = `Blake2s(["STARKNET_STATE_V0", storage_root, class_root])`;
/// - the leaf for storage key `k` sits at the low 251 bits of `Blake2s([k])`
///   (storage leaves only; contract and class leaves are not shuffled);
/// - class leaves stay Poseidon.
struct Blake2s;

/// Blake2s over felts, as in Cairo (`encode_felt252_data_and_calc_blake_hash`).
struct Blake2sHash;

impl FeltHash for Blake2sHash {
    fn hash(a: Felt, b: Felt) -> Felt {
        from_core(Blake2Felt252::hash(&to_core(a), &to_core(b)))
    }
}

impl Scheme for Blake2s {
    const NAME: &'static str = "blake2s";
    type StorageHash = Blake2sHash;
    type ClassHash = Blake2sHash;

    fn storage_leaf_path(key: Felt) -> BitVec<u8, Msb0> {
        // `view_bits` returns the low 251 bits.
        from_core(Blake2Felt252::hash_single(&to_core(key)))
            .view_bits()
            .to_bitvec()
    }

    fn contract_leaf(class_hash: Felt, storage_root: Felt, nonce: Felt) -> Felt {
        blake2s_array(&[class_hash, storage_root, nonce, Felt::ZERO])
    }

    fn state_root(storage_root: Felt, class_root: Felt, _: StarknetVersion) -> Felt {
        blake2s_array(&[felt_bytes!(b"STARKNET_STATE_V0"), storage_root, class_root])
    }
}

fn blake2s_array(felts: &[Felt]) -> Felt {
    let felts: Vec<CoreFelt> = felts.iter().copied().map(to_core).collect();
    from_core(Blake2Felt252::hash_array(&felts))
}

fn to_core(felt: Felt) -> CoreFelt {
    CoreFelt::from_bytes_be(felt.as_be_bytes())
}

fn from_core(felt: CoreFelt) -> Felt {
    Felt::from_be_bytes(felt.to_bytes_be()).expect("Both felt types use the same field")
}

// ---------------------------------------------------------------------------
// Loading the flat state
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Contract {
    address: Felt,
    class_hash: Felt,
    nonce: Felt,
    /// Non-zero storage values, as `(key, value)`.
    storage: Vec<(Felt, Felt)>,
}

struct State {
    tip: BlockNumber,
    version: StarknetVersion,
    header_state_commitment: Felt,
    /// Sorted by the number of storage leaves, largest first.
    contracts: Vec<Contract>,
    /// `(sierra class hash, compiled class hash)`.
    classes: Vec<(Felt, Felt)>,
}

/// Reads the latest value of every key from the flat state tables.
///
/// Rows are read in index order, so for each key the last row read is the
/// latest one.
fn load_state(db: &Path) -> anyhow::Result<State> {
    use std::collections::HashMap;

    use rusqlite::OpenFlags;

    let conn = rusqlite::Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("Opening {}", db.display()))?;

    let (tip, header_state_commitment, version) = conn
        .query_row(
            "SELECT number, state_commitment, version FROM block_headers ORDER BY number DESC \
             LIMIT 1",
            [],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, Vec<u8>>(1)?,
                    row.get::<_, u32>(2)?,
                ))
            },
        )
        .context("Reading the latest block header")?;

    let mut contracts: HashMap<Felt, Contract> = HashMap::new();
    let mut contract_by_id: HashMap<i64, Felt> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT id, contract_address FROM contract_addresses")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            contract_by_id.insert(row.get(0)?, felt(row.get_ref(1)?.as_blob()?)?);
        }
    }
    let contract_by_id = |id: i64| {
        contract_by_id
            .get(&id)
            .copied()
            .with_context(|| format!("Unknown contract address id {id}"))
    };

    // Storage. Rows of one key are adjacent, so a repeated key replaces the
    // last value pushed.
    {
        let mut stmt = conn.prepare(
            "SELECT su.contract_address_id, sa.storage_address, su.storage_value
             FROM storage_updates su
                 INDEXED BY storage_updates_contract_address_id_storage_address_id_block_number
             CROSS JOIN storage_addresses sa ON sa.id = su.storage_address_id
             ORDER BY su.contract_address_id, su.storage_address_id, su.block_number",
        )?;
        let mut rows = stmt.query([])?;
        let mut count = 0u64;
        while let Some(row) = rows.next()? {
            let address = contract_by_id(row.get(0)?)?;
            let key = felt(row.get_ref(1)?.as_blob()?)?;
            let value = felt(row.get_ref(2)?.as_blob()?)?;
            let storage = &mut contracts.entry(address).or_default().storage;
            match storage.last_mut() {
                Some((last_key, last_value)) if *last_key == key => *last_value = value,
                _ => storage.push((key, value)),
            }
            count += 1;
            if count.is_multiple_of(50_000_000) {
                eprintln!("Read {count} storage rows");
            }
        }
    }

    // Nonces.
    {
        let mut stmt = conn.prepare(
            "SELECT contract_address_id, nonce FROM nonce_updates
             ORDER BY contract_address_id, block_number",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let address = contract_by_id(row.get(0)?)?;
            contracts.entry(address).or_default().nonce = felt(row.get_ref(1)?.as_blob()?)?;
        }
    }

    // Class hashes (deployments and class replacements).
    {
        let mut stmt = conn.prepare(
            "SELECT contract_address, class_hash FROM contract_updates
             ORDER BY contract_address, block_number",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let address = felt(row.get_ref(0)?.as_blob()?)?;
            contracts.entry(address).or_default().class_hash = felt(row.get_ref(1)?.as_blob()?)?;
        }
    }

    // Classes trie leaves: the latest compiled class hash of every declared
    // Sierra class (compiled class hash migrations add newer rows).
    let mut classes: HashMap<Felt, Felt> = HashMap::new();
    {
        let mut stmt = conn.prepare(
            "SELECT hash, compiled_class_hash FROM casm_class_hashes
             WHERE block_number IS NOT NULL
             ORDER BY hash, block_number",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            classes.insert(
                felt(row.get_ref(0)?.as_blob()?)?,
                felt(row.get_ref(1)?.as_blob()?)?,
            );
        }
    }

    let mut contracts: Vec<Contract> = contracts
        .into_iter()
        .map(|(address, mut contract)| {
            contract.address = address;
            // A zero value means the key was deleted.
            contract.storage.retain(|(_, value)| *value != Felt::ZERO);
            // Drop the spare capacity left by `Vec` growth and deleted keys.
            contract.storage.shrink_to_fit();
            contract
        })
        .collect();
    // Largest first, so the slowest tries start early and the top of the list
    // can be reported.
    contracts.sort_by_key(|c| std::cmp::Reverse(c.storage.len()));

    Ok(State {
        tip: BlockNumber::new(u64::try_from(tip)?).context("Block number out of range")?,
        version: StarknetVersion::from_u32(version),
        header_state_commitment: felt(&header_state_commitment)?,
        contracts,
        classes: classes.into_iter().collect(),
    })
}

/// Decodes a felt stored as a big-endian blob, possibly without leading zeros.
fn felt(blob: &[u8]) -> anyhow::Result<Felt> {
    anyhow::ensure!(blob.len() <= 32, "Felt blob longer than 32 bytes");
    let mut bytes = [0u8; 32];
    bytes[32 - blob.len()..].copy_from_slice(blob);
    Felt::from_be_bytes(bytes).context("Felt out of range")
}

// ---------------------------------------------------------------------------
// Building the tries
// ---------------------------------------------------------------------------

/// The tries are built from an empty tree with every leaf in memory, so the
/// storage is never read.
struct NoStorage;

impl pathfinder_merkle_tree::storage::Storage for NoStorage {
    fn get(&self, _: TrieStorageIndex) -> anyhow::Result<Option<StoredNode>> {
        Ok(None)
    }

    fn hash(&self, _: TrieStorageIndex) -> anyhow::Result<Option<Felt>> {
        Ok(None)
    }

    fn leaf(&self, _: &bitvec::slice::BitSlice<u8, Msb0>) -> anyhow::Result<Option<Felt>> {
        Ok(None)
    }
}

/// Builds a trie from its leaves and returns the trie update holding all its
/// nodes.
fn build_trie<H: FeltHash>(
    leaves: impl IntoIterator<Item = (BitVec<u8, Msb0>, Felt)>,
) -> anyhow::Result<TrieUpdate> {
    let mut tree = MerkleTree::<H, 251>::empty();
    for (path, value) in leaves {
        tree.set(&NoStorage, path, value)?;
    }
    tree.commit(&NoStorage)
}

#[derive(Clone, Copy)]
enum Trie {
    Storage,
    Contracts,
    Classes,
}

/// Sends tries to the writer thread; joining it returns the time spent
/// writing.
type Writer = (
    SyncSender<(Trie, TrieUpdate)>,
    JoinHandle<anyhow::Result<Duration>>,
);

/// Writes trie nodes to the output database on its own thread, like
/// pathfinder's single writer.
fn spawn_writer(out: &Path, block: BlockNumber) -> anyhow::Result<Writer> {
    anyhow::ensure!(
        !out.exists(),
        "Output database {} already exists",
        out.display()
    );
    let storage = pathfinder_storage::StorageBuilder::file(out.to_path_buf())
        .trie_prune_mode(Some(pathfinder_storage::TriePruneMode::Archive))
        .migrate()?
        .create_pool(NonZeroU32::new(1).unwrap())?;

    // The bound counts tries, not nodes, and the largest tries come first, so
    // keep it small: a full queue of large tries could hold gigabytes.
    let (sender, receiver) = sync_channel::<(Trie, TrieUpdate)>(4);
    let handle = std::thread::spawn(move || {
        const NODES_PER_COMMIT: usize = 1_000_000;
        let mut connection = storage.connection()?;
        let mut tx = connection.transaction()?;
        let mut busy = Duration::ZERO;
        let mut nodes_since_commit = 0;
        for (trie, update) in receiver {
            let started = Instant::now();
            match trie {
                Trie::Storage => tx.insert_contract_trie(&update, block)?,
                Trie::Contracts => tx.insert_storage_trie(&update, block)?,
                Trie::Classes => tx.insert_class_trie(&update, block)?,
            };
            nodes_since_commit += update.nodes_added.len();
            if nodes_since_commit >= NODES_PER_COMMIT {
                tx.commit()?;
                tx = connection.transaction()?;
                nodes_since_commit = 0;
            }
            busy += started.elapsed();
        }
        let started = Instant::now();
        tx.commit()?;
        Ok(busy + started.elapsed())
    });

    Ok((sender, handle))
}

fn rebuild<S: Scheme>(db: &Path, out: Option<&Path>) -> anyhow::Result<Report> {
    let started = Instant::now();
    let mut state = load_state(db)?;
    let load_time = started.elapsed();
    eprintln!(
        "Loaded state at block {} in {:.1}s: {} contracts, {} storage leaves, {} classes",
        state.tip,
        load_time.as_secs_f64(),
        state.contracts.len(),
        state
            .contracts
            .iter()
            .map(|c| c.storage.len())
            .sum::<usize>(),
        state.classes.len()
    );

    // The output database is created before the timer starts.
    let writer = out.map(|out| spawn_writer(out, state.tip)).transpose()?;
    let sender = writer.as_ref().map(|(sender, _)| sender.clone());
    let send = |trie: Trie, update: TrieUpdate| -> anyhow::Result<()> {
        if let Some(sender) = &sender {
            if !update.nodes_added.is_empty() {
                sender
                    .send((trie, update))
                    .context("Writer thread stopped")?;
            }
        }
        Ok(())
    };

    // Storage tries, one per contract, in parallel.
    let started = Instant::now();
    let done = AtomicUsize::new(0);
    let storage_tries: Vec<StorageTrieResult> = state
        .contracts
        .par_iter_mut()
        .with_max_len(1)
        .map(|contract| {
            let started = Instant::now();
            // The leaves are not needed after the trie is built, so free them
            // as soon as possible.
            let storage = std::mem::take(&mut contract.storage);
            let leaves = storage.len();
            let update = build_trie::<S::StorageHash>(
                storage
                    .into_iter()
                    .map(|(key, value)| (S::storage_leaf_path(key), value)),
            )?;
            let root = update.root_commitment;
            let nodes = update.nodes_added.len();
            send(Trie::Storage, update)?;

            let done = done.fetch_add(1, Ordering::Relaxed) + 1;
            if done.is_multiple_of(100_000) {
                eprintln!("Built {done} storage tries");
            }

            Ok(StorageTrieResult {
                leaves,
                root,
                nodes,
                time: started.elapsed(),
            })
        })
        .collect::<anyhow::Result<_>>()?;
    let storage_tries_time = started.elapsed();

    // Contracts trie.
    let started = Instant::now();
    let mut contracts_without_class = 0;
    let mut contract_leaves = Vec::with_capacity(state.contracts.len());
    for (contract, trie) in state.contracts.iter().zip(&storage_tries) {
        let is_system = ContractAddress(contract.address).is_system_contract();
        if is_system && trie.root == Felt::ZERO {
            // A system contract without storage has no leaf.
            continue;
        }
        if !is_system && contract.class_hash == Felt::ZERO {
            contracts_without_class += 1;
        }
        let leaf = S::contract_leaf(contract.class_hash, trie.root, contract.nonce);
        contract_leaves.push((contract.address.view_bits().to_bitvec(), leaf));
    }
    let update = build_trie::<S::StorageHash>(contract_leaves)?;
    let storage_root = update.root_commitment;
    let contracts_trie_nodes = update.nodes_added.len();
    send(Trie::Contracts, update)?;
    let contracts_trie_time = started.elapsed();

    // Classes trie. Class leaves stay Poseidon in both schemes.
    let started = Instant::now();
    let update = build_trie::<S::ClassHash>(state.classes.iter().map(|(sierra, casm)| {
        let leaf = calculate_class_commitment_leaf_hash(CasmHash(*casm)).0;
        (sierra.view_bits().to_bitvec(), leaf)
    }))?;
    let class_root = update.root_commitment;
    let classes_trie_nodes = update.nodes_added.len();
    send(Trie::Classes, update)?;
    let classes_trie_time = started.elapsed();

    let root = S::state_root(storage_root, class_root, state.version);

    // Wait for the writer to finish.
    let started = Instant::now();
    drop(sender);
    let writer_busy = match writer {
        Some((sender, handle)) => {
            drop(sender);
            Some(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("Writer thread panicked"))??,
            )
        }
        None => None,
    };
    let writer_wait_time = started.elapsed();

    let largest = state
        .contracts
        .iter()
        .zip(&storage_tries)
        .take(10)
        .map(|(contract, trie)| (contract.address, trie.leaves, trie.time))
        .collect();

    Ok(Report {
        scheme: S::NAME,
        db: db.to_path_buf(),
        out: out.map(Path::to_path_buf),
        threads: rayon::current_num_threads(),
        tip: state.tip,
        contracts: state.contracts.len(),
        contracts_without_class,
        storage_leaves: storage_tries.iter().map(|t| t.leaves).sum(),
        classes: state.classes.len(),
        largest,
        load_time,
        storage_tries_time,
        contracts_trie_time,
        classes_trie_time,
        writer_wait_time,
        writer_busy,
        storage_tries_nodes: storage_tries.iter().map(|t| t.nodes).sum(),
        contracts_trie_nodes,
        classes_trie_nodes,
        root,
        header_state_commitment: state.header_state_commitment,
    })
}

struct StorageTrieResult {
    leaves: usize,
    root: Felt,
    nodes: usize,
    time: Duration,
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

struct Report {
    scheme: &'static str,
    db: PathBuf,
    out: Option<PathBuf>,
    threads: usize,
    tip: BlockNumber,
    contracts: usize,
    contracts_without_class: usize,
    storage_leaves: usize,
    classes: usize,
    /// `(address, storage leaves, storage trie build time)`.
    largest: Vec<(Felt, usize, Duration)>,
    load_time: Duration,
    storage_tries_time: Duration,
    contracts_trie_time: Duration,
    classes_trie_time: Duration,
    writer_wait_time: Duration,
    writer_busy: Option<Duration>,
    storage_tries_nodes: usize,
    contracts_trie_nodes: usize,
    classes_trie_nodes: usize,
    root: Felt,
    header_state_commitment: Felt,
}

impl Report {
    fn to_markdown(&self) -> String {
        use std::fmt::Write as _;

        let secs = |d: Duration| format!("{:.2}", d.as_secs_f64());
        let tries_time = self.storage_tries_time
            + self.contracts_trie_time
            + self.classes_trie_time
            + self.writer_wait_time;
        let check = if self.scheme == Legacy::NAME {
            if self.root == self.header_state_commitment {
                "match"
            } else {
                "MISMATCH"
            }
        } else {
            "n/a (no Blake root on chain)"
        };

        let mut s = String::new();
        let _ = writeln!(
            s,
            "## {} at block {} ({} UTC)\n",
            self.scheme,
            self.tip,
            time::OffsetDateTime::now_utc()
        );
        let _ = writeln!(s, "| Parameter | Value |\n|---|---|");
        let _ = writeln!(s, "| Database | {} |", self.db.display());
        let _ = writeln!(s, "| Scheme | {} |", self.scheme);
        let _ = writeln!(s, "| Threads | {} |", self.threads);
        let _ = writeln!(
            s,
            "| Persist to | {} |",
            self.out
                .as_ref()
                .map_or("no".to_owned(), |p| p.display().to_string())
        );

        let _ = writeln!(s, "\n| State | Count |\n|---|---|");
        let _ = writeln!(s, "| Contracts | {} |", self.contracts);
        let _ = writeln!(s, "| Storage leaves | {} |", self.storage_leaves);
        let _ = writeln!(s, "| Classes | {} |", self.classes);
        let _ = writeln!(
            s,
            "| Contracts without class hash | {} |",
            self.contracts_without_class
        );

        let _ = writeln!(s, "\n| Step | Seconds |\n|---|---|");
        let _ = writeln!(s, "| Load state | {} |", secs(self.load_time));
        let _ = writeln!(s, "| Storage tries | {} |", secs(self.storage_tries_time));
        let _ = writeln!(s, "| Contracts trie | {} |", secs(self.contracts_trie_time));
        let _ = writeln!(s, "| Classes trie | {} |", secs(self.classes_trie_time));
        let _ = writeln!(s, "| Wait for writer | {} |", secs(self.writer_wait_time));
        let _ = writeln!(
            s,
            "| **Tries ready (all but load)** | {} |",
            secs(tries_time)
        );
        let _ = writeln!(s, "| **Total** | {} |", secs(self.load_time + tries_time));
        if let Some(busy) = self.writer_busy {
            let _ = writeln!(s, "| Writer busy (overlaps the above) | {} |", secs(busy));
        }

        let _ = writeln!(s, "\n| Trie | Nodes |\n|---|---|");
        let _ = writeln!(s, "| Storage tries | {} |", self.storage_tries_nodes);
        let _ = writeln!(s, "| Contracts trie | {} |", self.contracts_trie_nodes);
        let _ = writeln!(s, "| Classes trie | {} |", self.classes_trie_nodes);
        let _ = writeln!(
            s,
            "| Total | {} |",
            self.storage_tries_nodes + self.contracts_trie_nodes + self.classes_trie_nodes
        );

        let _ = writeln!(
            s,
            "\n| Largest contract | Storage leaves | Storage trie seconds |\n|---|---|---|"
        );
        for (address, leaves, time) in &self.largest {
            let _ = writeln!(s, "| {address} | {leaves} | {} |", secs(*time));
        }

        let _ = writeln!(s, "\n| Root | Value |\n|---|---|");
        let _ = writeln!(s, "| Computed | {} |", self.root);
        let _ = writeln!(
            s,
            "| Header state commitment | {} |",
            self.header_state_commitment
        );
        let _ = writeln!(s, "| Check | {check} |");
        s
    }
}

#[cfg(test)]
mod tests {
    use pathfinder_merkle_tree::starknet_state::update_starknet_state;
    use pathfinder_storage::fake;

    use super::*;

    /// Builds a database with fake blocks whose tries and state commitments
    /// come from pathfinder's own sync code, then checks that the `legacy`
    /// rebuild gives the same root as the latest header.
    #[test]
    fn rebuild_matches_header_state_commitment() {
        let dir = std::env::temp_dir().join(format!("blake_trie_rebuild_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("db.sqlite");

        let storage = pathfinder_storage::StorageBuilder::file(db.clone())
            .trie_prune_mode(Some(pathfinder_storage::TriePruneMode::Archive))
            .migrate()
            .unwrap()
            .create_pool(NonZeroU32::new(32).unwrap())
            .unwrap();
        let blocks = fake::generate::with_config(
            10,
            fake::Config {
                update_tries: Box::new(update_starknet_state),
                ..Default::default()
            },
        );
        fake::fill(&storage, &blocks, Some(Box::new(update_starknet_state)));

        let report = rebuild::<Legacy>(&db, None).unwrap();
        assert!(report.storage_leaves > 0);
        assert!(report.classes > 0);
        assert_eq!(report.root, report.header_state_commitment);

        // Blake2s gives a different root, and persisting writes every node.
        let out = dir.join("out.sqlite");
        let report = rebuild::<Blake2s>(&db, Some(&out)).unwrap();
        assert_ne!(report.root, report.header_state_commitment);
        let stored: i64 = ["trie_contracts", "trie_storage", "trie_class"]
            .iter()
            .map(|table| {
                rusqlite::Connection::open(&out)
                    .unwrap()
                    .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
                        row.get::<_, i64>(0)
                    })
                    .unwrap()
            })
            .sum();
        assert_eq!(
            usize::try_from(stored).unwrap(),
            report.storage_tries_nodes + report.contracts_trie_nodes + report.classes_trie_nodes
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
