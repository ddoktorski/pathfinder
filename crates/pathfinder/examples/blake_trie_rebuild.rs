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
//! `<db.sqlite> check-classes` instead compares the classes trie built from the
//! flat state with the one pathfinder stored, class by class, and prints the
//! classes that differ with every compiled class hash known for them and
//! whether it gives the stored hash (takes seconds).
//!
//! The source database is opened read-only. If `out.sqlite` is given, it must
//! not exist yet; all trie nodes are written to it, to also measure the cost
//! of persisting them. Set `RAYON_NUM_THREADS` to limit the number of threads.

use std::collections::HashMap;
use std::io::Write as _;
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Context;
use bitvec::prelude::{BitSlice, BitVec, Msb0};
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
#[cfg(doc)]
use pathfinder_merkle_tree::tree::MerkleTree;
use pathfinder_storage::{
    Node,
    NodeRef,
    RootIndexUpdate,
    StoredNode,
    TrieStorageIndex,
    TrieUpdate,
};
use rusqlite::OptionalExtension;
use starknet_types_core::felt::Felt as CoreFelt;
use starknet_types_core::hash::{Blake2Felt252, StarkHash};

const RESULTS_FILE: &str = "blake_rebuild_results";

fn main() -> anyhow::Result<()> {
    const USAGE: &str =
        "Usage: blake_trie_rebuild <db.sqlite> <legacy|blake2s|check-classes> [out.sqlite]";
    let mut args = std::env::args().skip(1);
    let db = PathBuf::from(args.next().context(USAGE)?);
    let scheme = args.next().context(USAGE)?;
    let out = args.next().map(PathBuf::from);

    if scheme == "check-classes" {
        println!("{}", check_classes(&db)?);
        return Ok(());
    }

    let report = match scheme.as_str() {
        "legacy" => rebuild::<Legacy>(&db, out.as_deref(), FLUSH_NODES)?,
        "blake2s" => rebuild::<Blake2s>(&db, out.as_deref(), FLUSH_NODES)?,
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
    /// Path of the leaf for storage key `key` in a storage trie, as a
    /// [path_key].
    fn storage_leaf_key(key: Felt) -> Felt;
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

    fn storage_leaf_key(key: Felt) -> Felt {
        path_key(key)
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

    fn storage_leaf_key(key: Felt) -> Felt {
        path_key(from_core(Blake2Felt252::hash_single(&to_core(key))))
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

/// Upper bound on the storage leaves waiting for, or in, a storage trie build.
/// The reader stops when it is reached. A single contract above the bound is
/// still built, alone.
const MAX_IN_FLIGHT_LEAVES: usize = 16_000_000;

/// Trie nodes a builder keeps before writing a finished subtree to the output
/// database.
const FLUSH_NODES: usize = 1_000_000;

#[derive(Default)]
struct Contract {
    class_hash: Felt,
    nonce: Felt,
    storage_root: Felt,
}

/// Everything but the storage, which is streamed (see [build_storage_tries]).
struct Metadata {
    tip: BlockNumber,
    version: StarknetVersion,
    header_state_commitment: Felt,
    contract_by_id: HashMap<i64, Felt>,
    contracts: HashMap<Felt, Contract>,
    /// `(sierra class hash, compiled class hash)`.
    classes: Vec<(Felt, Felt)>,
}

fn open(db: &Path) -> anyhow::Result<rusqlite::Connection> {
    rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("Opening {}", db.display()))
}

/// Reads the latest nonce and class hash of every contract and the classes.
///
/// Rows are read in index order, so for each key the last row read is the
/// latest one.
fn load_metadata(conn: &rusqlite::Connection) -> anyhow::Result<Metadata> {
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

    let mut contract_by_id: HashMap<i64, Felt> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT id, contract_address FROM contract_addresses")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            contract_by_id.insert(row.get(0)?, felt(row.get_ref(1)?.as_blob()?)?);
        }
    }

    let mut contracts: HashMap<Felt, Contract> = HashMap::new();

    // Nonces.
    {
        let mut stmt = conn.prepare(
            "SELECT contract_address_id, nonce FROM nonce_updates
             ORDER BY contract_address_id, block_number",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let address = contract_address(&contract_by_id, row.get(0)?)?;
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

    let classes = load_classes(conn)?;

    Ok(Metadata {
        tip: BlockNumber::new(u64::try_from(tip)?).context("Block number out of range")?,
        version: StarknetVersion::from_u32(version),
        header_state_commitment: felt(&header_state_commitment)?,
        contract_by_id,
        contracts,
        classes: classes.into_iter().collect(),
    })
}

/// Classes trie leaves: the latest compiled class hash of every declared
/// Sierra class (compiled class hash migrations add newer rows).
///
/// A reorg that reverts a declaration only clears the class's
/// `class_definitions.block_number`, and leaves its `casm_class_hashes` row, so
/// only classes with a declaration block count.
fn load_classes(conn: &rusqlite::Connection) -> anyhow::Result<HashMap<Felt, Felt>> {
    let mut classes = HashMap::new();
    let mut stmt = conn.prepare(
        "SELECT ch.hash, ch.compiled_class_hash
         FROM casm_class_hashes ch
         JOIN class_definitions cd ON cd.hash = ch.hash
         WHERE ch.block_number IS NOT NULL AND cd.block_number IS NOT NULL
         ORDER BY ch.hash, ch.block_number",
    )?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        classes.insert(
            felt(row.get_ref(0)?.as_blob()?)?,
            felt(row.get_ref(1)?.as_blob()?)?,
        );
    }
    Ok(classes)
}

fn contract_address(contract_by_id: &HashMap<i64, Felt>, id: i64) -> anyhow::Result<Felt> {
    contract_by_id
        .get(&id)
        .copied()
        .with_context(|| format!("Unknown contract address id {id}"))
}

/// Decodes a felt stored as a big-endian blob, possibly without leading zeros.
fn felt(blob: &[u8]) -> anyhow::Result<Felt> {
    anyhow::ensure!(blob.len() <= 32, "Felt blob longer than 32 bytes");
    let mut bytes = [0u8; 32];
    bytes[32 - blob.len()..].copy_from_slice(blob);
    Felt::from_be_bytes(bytes).context("Felt out of range")
}

/// Counts the storage leaves held by storage trie builds, to bound memory.
#[derive(Default)]
struct InFlight {
    leaves: Mutex<usize>,
    released: Condvar,
}

impl InFlight {
    fn acquire(&self, leaves: usize) {
        let mut in_flight = self.leaves.lock().unwrap();
        while *in_flight > 0 && *in_flight + leaves > MAX_IN_FLIGHT_LEAVES {
            in_flight = self.released.wait(in_flight).unwrap();
        }
        *in_flight += leaves;
    }

    fn release(&self, leaves: usize) {
        *self.leaves.lock().unwrap() -= leaves;
        self.released.notify_all();
    }
}

/// Streams the storage of all contracts, contract by contract, and builds each
/// contract's storage trie on the rayon pool as soon as its rows are read.
fn build_storage_tries<S: Scheme>(
    conn: &rusqlite::Connection,
    contract_by_id: &HashMap<i64, Felt>,
    sink: Option<&SyncSender<WriteRequest>>,
    flush_nodes: usize,
) -> anyhow::Result<Vec<StorageTrieResult>> {
    let results = Mutex::new(Vec::new());
    let in_flight = InFlight::default();
    let done = AtomicUsize::new(0);

    // `in_place_scope` runs the reader on this thread, outside the pool, so
    // waiting for builds to finish never blocks a worker.
    rayon::in_place_scope(|scope| -> anyhow::Result<()> {
        let submit = |address: Felt, mut storage: Vec<(Felt, Felt)>| {
            // A zero value means the key was deleted.
            storage.retain(|(_, value)| *value != Felt::ZERO);
            let leaves = storage.len();
            in_flight.acquire(leaves);
            let (results, in_flight, done) = (&results, &in_flight, &done);
            scope.spawn(move |_| {
                let started = Instant::now();
                let result = build_trie::<S::StorageHash>(
                    storage
                        .into_iter()
                        .map(|(key, value)| (S::storage_leaf_key(key), value))
                        .collect(),
                    Trie::Storage,
                    sink,
                    flush_nodes,
                )
                .map(|(root, nodes)| StorageTrieResult {
                    address,
                    leaves,
                    root,
                    nodes,
                    time: started.elapsed(),
                });
                in_flight.release(leaves);
                results.lock().unwrap().push(result);

                let done = done.fetch_add(1, Ordering::Relaxed) + 1;
                if done.is_multiple_of(100_000) {
                    eprintln!("Built {done} storage tries");
                }
            });
        };

        let mut stmt = conn.prepare(
            "SELECT su.contract_address_id, sa.storage_address, su.storage_value
             FROM storage_updates su
                 INDEXED BY storage_updates_contract_address_id_storage_address_id_block_number
             CROSS JOIN storage_addresses sa ON sa.id = su.storage_address_id
             ORDER BY su.contract_address_id, su.storage_address_id, su.block_number",
        )?;
        let mut rows = stmt.query([])?;
        let mut current: Option<i64> = None;
        let mut storage: Vec<(Felt, Felt)> = Vec::new();
        let mut count = 0u64;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            if current != Some(id) {
                if let Some(previous) = current {
                    submit(
                        contract_address(contract_by_id, previous)?,
                        std::mem::take(&mut storage),
                    );
                }
                current = Some(id);
            }
            // Rows of one key are adjacent, so a repeated key replaces the
            // last value pushed.
            let key = felt(row.get_ref(1)?.as_blob()?)?;
            let value = felt(row.get_ref(2)?.as_blob()?)?;
            match storage.last_mut() {
                Some((last_key, last_value)) if *last_key == key => *last_value = value,
                _ => storage.push((key, value)),
            }
            count += 1;
            if count.is_multiple_of(50_000_000) {
                eprintln!("Read {count} storage rows");
            }
        }
        if let Some(previous) = current {
            submit(contract_address(contract_by_id, previous)?, storage);
        }
        Ok(())
    })?;

    results.into_inner().unwrap().into_iter().collect()
}

// ---------------------------------------------------------------------------
// Building the tries
// ---------------------------------------------------------------------------

/// The leaf at the 251-bit path of `felt`, as a felt, so that sorting keys
/// sorts paths.
fn path_key(felt: Felt) -> Felt {
    Felt::from_bits(felt.view_bits()).expect("251 bits fit in a felt")
}

/// Builds a trie from its leaves, as `(path key, value)`, and returns its root
/// and number of nodes. If `sink` is given, the nodes are written to the
/// output database, in subtrees of at least `flush_nodes` nodes.
///
/// The leaves are sorted and the trie is built bottom-up, so beside the
/// leaves only the nodes not yet written are held in memory.
fn build_trie<H: FeltHash>(
    mut leaves: Vec<(Felt, Felt)>,
    trie: Trie,
    sink: Option<&SyncSender<WriteRequest>>,
    flush_nodes: usize,
) -> anyhow::Result<(Felt, usize)> {
    leaves.retain(|(_, value)| *value != Felt::ZERO);
    if leaves.is_empty() {
        return Ok((Felt::ZERO, 0));
    }
    leaves.sort_unstable_by_key(|(key, _)| *key);
    // Equal keys could only come from colliding truncated hashes.
    leaves.dedup_by_key(|(key, _)| *key);

    let mut builder = TrieBuilder::<H> {
        trie,
        sink,
        flush_nodes,
        nodes: Vec::new(),
        count: 0,
        _hasher: PhantomData,
    };
    let (root, _) = builder.subtree(&leaves, 0)?;
    drop(leaves);
    if !builder.nodes.is_empty() {
        builder.flush(0, root, false)?;
    }
    Ok((root, builder.count))
}

/// A request to the writer thread. If `reply` is given, the writer sends back
/// the storage index of the update's root, the last node.
struct WriteRequest {
    trie: Trie,
    update: TrieUpdate,
    reply: Option<SyncSender<TrieStorageIndex>>,
}

/// Hash of an edge node with `path` above a child with hash `child`.
fn edge_hash<H: FeltHash>(child: Felt, path: &BitSlice<u8, Msb0>) -> anyhow::Result<Felt> {
    let mut length = [0u8; 32];
    length[31] = u8::try_from(path.len())?;
    Ok(H::hash(child, Felt::from_bits(path)?) + Felt::from_be_bytes(length)?)
}

struct TrieBuilder<'a, H> {
    trie: Trie,
    sink: Option<&'a SyncSender<WriteRequest>>,
    flush_nodes: usize,
    /// Nodes not written yet, children before parents, like
    /// [TrieUpdate::nodes_added]. Empty without a sink.
    nodes: Vec<(Felt, Node)>,
    count: usize,
    _hasher: PhantomData<H>,
}

impl<H: FeltHash> TrieBuilder<'_, H> {
    /// Builds the subtree of `leaves`, which are sorted and share their first
    /// `depth` bits. Returns its hash and, unless it is a leaf, a reference to
    /// its root node, as in [MerkleTree::commit].
    fn subtree(
        &mut self,
        leaves: &[(Felt, Felt)],
        depth: usize,
    ) -> anyhow::Result<(Felt, Option<NodeRef>)> {
        if depth == 251 {
            anyhow::ensure!(leaves.len() == 1, "Duplicate leaf");
            return Ok((leaves[0].1, None));
        }

        let start = self.nodes.len();
        let first = leaves[0].0.view_bits();
        let last = leaves[leaves.len() - 1].0.view_bits();
        let common = first[depth..]
            .iter()
            .zip(last[depth..].iter())
            .take_while(|(a, b)| a == b)
            .count();

        let (hash, node) = if common > 0 {
            let path = first[depth..depth + common].to_bitvec();
            let (child_hash, child) = self.subtree(leaves, depth + common)?;
            let hash = edge_hash::<H>(child_hash, &path)?;
            let node = match child {
                None => Node::LeafEdge { path },
                Some(child) => Node::Edge { child, path },
            };
            (hash, node)
        } else {
            let split = leaves.partition_point(|(key, _)| !key.view_bits()[depth]);
            let (left_hash, left) = self.subtree(&leaves[..split], depth + 1)?;
            let (right_hash, right) = self.subtree(&leaves[split..], depth + 1)?;
            let node = match (left, right) {
                (None, None) => Node::LeafBinary,
                (Some(left), Some(right)) => Node::Binary { left, right },
                _ => anyhow::bail!("Children of a binary node at different depths"),
            };
            (H::hash(left_hash, right_hash), node)
        };

        self.count += 1;
        if self.sink.is_none() {
            // Nothing is written, so the reference is never used.
            return Ok((hash, Some(NodeRef::Index(0))));
        }
        self.nodes.push((hash, node));
        if self.nodes.len() - start >= self.flush_nodes {
            let index = self.flush(start, hash, true)?.context("No root index")?;
            return Ok((hash, Some(NodeRef::StorageIndex(index))));
        }
        Ok((hash, Some(NodeRef::Index(self.nodes.len() - 1))))
    }

    /// Writes the nodes from `start` on, the subtree whose root is the last
    /// node, and waits for the root's storage index if `wait` is set.
    fn flush(
        &mut self,
        start: usize,
        root: Felt,
        wait: bool,
    ) -> anyhow::Result<Option<TrieStorageIndex>> {
        let sink = self.sink.context("Flushing without a sink")?;
        let rebase = |node_ref: NodeRef| match node_ref {
            NodeRef::Index(index) => NodeRef::Index(index - start),
            stored => stored,
        };
        let nodes_added = self
            .nodes
            .drain(start..)
            .map(|(hash, node)| {
                let node = match node {
                    Node::Binary { left, right } => Node::Binary {
                        left: rebase(left),
                        right: rebase(right),
                    },
                    Node::Edge { child, path } => Node::Edge {
                        child: rebase(child),
                        path,
                    },
                    leaf => leaf,
                };
                (hash, node)
            })
            .collect();
        let (reply, index) = if wait {
            let (sender, receiver) = sync_channel(1);
            (Some(sender), Some(receiver))
        } else {
            (None, None)
        };
        sink.send(WriteRequest {
            trie: self.trie,
            update: TrieUpdate {
                nodes_added,
                nodes_removed: Vec::new(),
                root_commitment: root,
            },
            reply,
        })
        .context("Writer thread stopped")?;
        match index {
            Some(index) => index.recv().context("Writer thread stopped").map(Some),
            None => Ok(None),
        }
    }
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
    SyncSender<WriteRequest>,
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

    // Every request holds at most about `2 * FLUSH_NODES` nodes.
    let (sender, receiver) = sync_channel::<WriteRequest>(4);
    let handle = std::thread::spawn(move || {
        const NODES_PER_COMMIT: usize = 1_000_000;
        let mut connection = storage.connection()?;
        let mut tx = connection.transaction()?;
        let mut busy = Duration::ZERO;
        let mut nodes_since_commit = 0;
        for WriteRequest {
            trie,
            update,
            reply,
        } in receiver
        {
            let started = Instant::now();
            // Pathfinder's table names: `trie_contracts` holds the storage
            // tries and `trie_storage` the contracts trie.
            let root = match trie {
                Trie::Storage => tx.insert_contract_trie(&update, block)?,
                Trie::Contracts => tx.insert_storage_trie(&update, block)?,
                Trie::Classes => tx.insert_class_trie(&update, block)?,
            };
            if let Some(reply) = reply {
                let RootIndexUpdate::Updated(index) = root else {
                    anyhow::bail!("Subtree root was not inserted");
                };
                // The builder only stops listening if it failed.
                let _ = reply.send(index);
            }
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

fn rebuild<S: Scheme>(db: &Path, out: Option<&Path>, flush_nodes: usize) -> anyhow::Result<Report> {
    let started = Instant::now();
    let conn = open(db)?;
    let metadata = load_metadata(&conn)?;
    let load_time = started.elapsed();
    eprintln!(
        "Loaded metadata at block {} in {:.1}s: {} contracts with a nonce or class, {} classes",
        metadata.tip,
        load_time.as_secs_f64(),
        metadata.contracts.len(),
        metadata.classes.len()
    );

    // The output database is created before the timer starts.
    let writer = out.map(|out| spawn_writer(out, metadata.tip)).transpose()?;
    let sink = writer.as_ref().map(|(sender, _)| sender);

    // Storage tries, read and built contract by contract.
    let started = Instant::now();
    let mut storage_tries =
        build_storage_tries::<S>(&conn, &metadata.contract_by_id, sink, flush_nodes)?;
    let storage_tries_time = started.elapsed();

    // Contracts trie.
    let started = Instant::now();
    let mut contracts = metadata.contracts;
    for trie in &storage_tries {
        contracts.entry(trie.address).or_default().storage_root = trie.root;
    }
    let mut contracts_without_class = 0;
    let mut contract_leaves = Vec::with_capacity(contracts.len());
    for (address, contract) in &contracts {
        let is_system = ContractAddress(*address).is_system_contract();
        if is_system && contract.storage_root == Felt::ZERO {
            // A system contract without storage has no leaf.
            continue;
        }
        if !is_system && contract.class_hash == Felt::ZERO {
            contracts_without_class += 1;
        }
        let leaf = S::contract_leaf(contract.class_hash, contract.storage_root, contract.nonce);
        contract_leaves.push((path_key(*address), leaf));
    }
    let (storage_root, contracts_trie_nodes) =
        build_trie::<S::StorageHash>(contract_leaves, Trie::Contracts, sink, flush_nodes)?;
    let contracts_trie_time = started.elapsed();

    // Classes trie. Class leaves stay Poseidon in both schemes.
    let started = Instant::now();
    let class_leaves = metadata
        .classes
        .iter()
        .map(|(sierra, casm)| {
            let leaf = calculate_class_commitment_leaf_hash(CasmHash(*casm)).0;
            (path_key(*sierra), leaf)
        })
        .collect();
    let (class_root, classes_trie_nodes) =
        build_trie::<S::ClassHash>(class_leaves, Trie::Classes, sink, flush_nodes)?;
    let classes_trie_time = started.elapsed();

    let root = S::state_root(storage_root, class_root, metadata.version);

    // Wait for the writer to finish.
    let started = Instant::now();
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

    storage_tries.sort_by_key(|t| std::cmp::Reverse(t.leaves));
    // Roots pathfinder stored for the latest block, to compare against when
    // the scheme is the one pathfinder uses.
    let is_legacy = S::NAME == Legacy::NAME;
    let largest = storage_tries
        .iter()
        .take(10)
        .map(|trie| -> anyhow::Result<LargestContract> {
            Ok(LargestContract {
                address: trie.address,
                leaves: trie.leaves,
                time: trie.time,
                root: trie.root,
                stored_root: if is_legacy {
                    stored_contract_root(&conn, trie.address)?
                } else {
                    None
                },
            })
        })
        .collect::<anyhow::Result<_>>()?;
    let (stored_contracts_root, stored_class_root) = if is_legacy {
        (
            stored_root(&conn, "trie_storage", "storage_roots")?,
            stored_root(&conn, "trie_class", "class_roots")?,
        )
    } else {
        (None, None)
    };

    Ok(Report {
        scheme: S::NAME,
        db: db.to_path_buf(),
        out: out.map(Path::to_path_buf),
        threads: rayon::current_num_threads(),
        tip: metadata.tip,
        contracts: contracts.len(),
        contracts_without_class,
        storage_leaves: storage_tries.iter().map(|t| t.leaves).sum(),
        classes: metadata.classes.len(),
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
        contracts_root: storage_root,
        class_root,
        stored_contracts_root,
        stored_class_root,
        root,
        header_state_commitment: metadata.header_state_commitment,
    })
}

/// Hash of the latest root pathfinder stored in `trie_table`, whose root
/// indices are in `roots_table`.
fn stored_root(
    conn: &rusqlite::Connection,
    trie_table: &str,
    roots_table: &str,
) -> anyhow::Result<Option<Felt>> {
    let hash: Option<Vec<u8>> = conn
        .query_row(
            &format!(
                "SELECT hash FROM {trie_table} WHERE idx = (SELECT root_index FROM {roots_table} \
                 ORDER BY block_number DESC LIMIT 1)"
            ),
            [],
            |row| row.get(0),
        )
        .optional()
        .with_context(|| format!("Reading the stored root from {trie_table}"))?;
    hash.as_deref().map(felt).transpose()
}

/// Hash of the latest storage root pathfinder stored for `address`.
fn stored_contract_root(
    conn: &rusqlite::Connection,
    address: Felt,
) -> anyhow::Result<Option<Felt>> {
    let hash: Option<Vec<u8>> = conn
        .query_row(
            "SELECT hash FROM trie_contracts WHERE idx = (SELECT root_index FROM contract_roots \
             WHERE contract_address = ? ORDER BY block_number DESC LIMIT 1)",
            [address.as_be_bytes().as_slice()],
            |row| row.get(0),
        )
        .optional()
        .with_context(|| format!("Reading the stored storage root of {address}"))?;
    hash.as_deref().map(felt).transpose()
}

struct LargestContract {
    address: Felt,
    leaves: usize,
    time: Duration,
    root: Felt,
    /// The root pathfinder stored, for the legacy scheme.
    stored_root: Option<Felt>,
}

struct StorageTrieResult {
    address: Felt,
    leaves: usize,
    root: Felt,
    nodes: usize,
    time: Duration,
}

// ---------------------------------------------------------------------------
// Classes trie check
// ---------------------------------------------------------------------------

/// Compares the classes trie built from `casm_class_hashes` with the classes
/// trie pathfinder stored for the latest block, class by class.
///
/// The stored trie holds node hashes but no leaf values, so each class is
/// checked through the node right above its leaf: an edge node over one leaf
/// or a binary node over two. Every class whose computed leaf does not give the
/// stored hash is listed with its `casm_class_hashes` rows, its
/// `casm_class_hashes_v2` hash and which of those compiled class hashes would
/// give the stored hash.
fn check_classes(db: &Path) -> anyhow::Result<String> {
    use std::fmt::Write as _;

    type H = <Legacy as Scheme>::ClassHash;
    let leaf = |casm: Felt| calculate_class_commitment_leaf_hash(CasmHash(casm)).0;

    let conn = open(db)?;
    let tip: i64 = conn.query_row("SELECT MAX(number) FROM block_headers", [], |row| {
        row.get(0)
    })?;
    let tip = BlockNumber::new(u64::try_from(tip)?).context("Block number out of range")?;
    let classes = load_classes(&conn)?;
    let (computed_root, _) = build_trie::<H>(
        classes
            .iter()
            .map(|(sierra, casm)| (path_key(*sierra), leaf(*casm)))
            .collect(),
        Trie::Classes,
        None,
        FLUSH_NODES,
    )?;

    // The stored trie is read with this read-only connection, not with
    // pathfinder_storage's storage manager: opening that loads the event
    // filters, whose size depends on cargo features.
    let root: i64 = conn
        .query_row(
            "SELECT root_index FROM class_roots WHERE block_number <= ? ORDER BY block_number \
             DESC LIMIT 1",
            [i64::try_from(tip.get())?],
            |row| row.get::<_, Option<i64>>(0),
        )
        .optional()?
        .flatten()
        .context("No stored classes trie root")?;
    let mut node_stmt = conn.prepare("SELECT data, hash FROM trie_class WHERE idx = ?")?;
    let mut read_node = |index: i64| -> anyhow::Result<(StoredNode, Felt)> {
        let (data, hash) = node_stmt
            .query_row([index], |row| {
                Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, Vec<u8>>(1)?))
            })
            .optional()?
            .with_context(|| format!("Missing stored node {index}"))?;
        Ok((decode_node(&data)?, felt(&hash)?))
    };
    let stored_root = read_node(root)?.1;

    // Walks the stored trie. A class is `Some(true)` when its computed leaf
    // gives the stored hash above it, `Some(false)` when it does not, and
    // `None` when the class has no computed leaf.
    let mut stored: HashMap<Felt, Option<bool>> = HashMap::new();
    // The stored node above each class, to test other compiled class hashes.
    let mut above: HashMap<Felt, Above> = HashMap::new();
    let mut stack = vec![(root, BitVec::<u8, Msb0>::new())];
    while let Some((index, prefix)) = stack.pop() {
        let (node, hash) = read_node(index)?;
        match node {
            StoredNode::Binary { left, right } => {
                for (child, bit) in [(left, false), (right, true)] {
                    let mut path = prefix.clone();
                    path.push(bit);
                    stack.push((child.to_i64(), path));
                }
            }
            StoredNode::Edge { child, path } => {
                let mut full = prefix;
                full.extend_from_bitslice(&path);
                stack.push((child.to_i64(), full));
            }
            StoredNode::LeafEdge { path } => {
                let mut full = prefix;
                full.extend_from_bitslice(&path);
                let sierra = Felt::from_bits(&full)?;
                let ok = match classes.get(&sierra) {
                    Some(casm) => Some(edge_hash::<H>(leaf(*casm), &path)? == hash),
                    None => None,
                };
                stored.insert(sierra, ok);
                above.insert(sierra, Above::Edge { path, hash });
            }
            StoredNode::LeafBinary => {
                let sierras = [false, true]
                    .map(|bit| {
                        let mut full = prefix.clone();
                        full.push(bit);
                        Felt::from_bits(&full)
                    })
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()?;
                let leaves: Vec<_> = sierras.iter().map(|s| classes.get(s).copied()).collect();
                let ok = match (leaves[0], leaves[1]) {
                    (Some(l), Some(r)) => Some(H::hash(leaf(l), leaf(r)) == hash),
                    _ => None,
                };
                for (side, (sierra, casm)) in sierras.iter().zip(&leaves).enumerate() {
                    // With a sibling missing, only the class that has a leaf
                    // is known to be fine or not; report both as unknown.
                    stored.insert(*sierra, casm.and(ok));
                    above.insert(
                        *sierra,
                        Above::Binary {
                            right: side == 1,
                            sibling: leaves[1 - side].map(leaf),
                            hash,
                        },
                    );
                }
            }
        }
    }

    let mut wrong: Vec<Felt> = stored
        .iter()
        .filter(|(_, ok)| **ok == Some(false))
        .map(|(sierra, _)| *sierra)
        .collect();
    let mut only_stored: Vec<Felt> = stored
        .iter()
        .filter(|(_, ok)| ok.is_none())
        .map(|(sierra, _)| *sierra)
        .collect();
    let mut only_computed: Vec<Felt> = classes
        .keys()
        .filter(|sierra| !stored.contains_key(sierra))
        .copied()
        .collect();
    wrong.sort();
    only_stored.sort();
    only_computed.sort();

    let mut s = String::new();
    let _ = writeln!(s, "## check-classes at block {tip}\n");
    let _ = writeln!(s, "| | Value |\n|---|---|");
    let _ = writeln!(s, "| Computed root | {computed_root} |");
    let _ = writeln!(s, "| Stored root | {stored_root} |");
    let _ = writeln!(s, "| Computed classes | {} |", classes.len());
    let _ = writeln!(s, "| Stored classes | {} |", stored.len());
    let _ = writeln!(s, "| Classes with a different leaf | {} |", wrong.len());
    let _ = writeln!(
        s,
        "| Stored classes without a computed leaf (or next to one) | {} |",
        only_stored.len()
    );
    let _ = writeln!(
        s,
        "| Computed classes missing from the stored trie | {} |",
        only_computed.len()
    );

    // Details of each differing class: every compiled class hash the database
    // knows for it, and whether it gives the stored hash.
    let mut history = conn.prepare(
        "SELECT block_number, compiled_class_hash FROM casm_class_hashes WHERE hash = ? ORDER BY \
         block_number",
    )?;
    let mut v2 =
        conn.prepare("SELECT compiled_class_hash FROM casm_class_hashes_v2 WHERE hash = ?")?;
    // Whether `casm` as the compiled class hash of `sierra` gives the stored
    // hash: "yes", "no", or "?" when the sibling leaf is unknown.
    let gives_stored = |sierra: &Felt, casm: Felt| -> anyhow::Result<&'static str> {
        let matches = match above.get(sierra) {
            None => return Ok("?"),
            Some(Above::Edge { path, hash }) => edge_hash::<H>(leaf(casm), path)? == *hash,
            Some(Above::Binary { sibling: None, .. }) => return Ok("?"),
            Some(Above::Binary {
                right,
                sibling: Some(sibling),
                hash,
            }) => {
                let (l, r) = if *right {
                    (*sibling, leaf(casm))
                } else {
                    (leaf(casm), *sibling)
                };
                H::hash(l, r) == *hash
            }
        };
        Ok(if matches { "yes" } else { "no" })
    };
    let mut declared = conn.prepare("SELECT block_number FROM class_definitions WHERE hash = ?")?;
    for (title, list) in [
        ("Classes with a different leaf", &wrong),
        ("Stored classes without a computed leaf", &only_stored),
        (
            "Computed classes missing from the stored trie",
            &only_computed,
        ),
    ] {
        if list.is_empty() {
            continue;
        }
        let _ = writeln!(
            s,
            "\n### {title} (first 50 of {})\n\nEach compiled class hash is followed by whether it \
             gives the stored hash.\n\n| Class | Declared at | casm_class_hashes (block: hash) | \
             casm_class_hashes_v2 |\n|---|---|---|---|",
            list.len()
        );
        for sierra in list.iter().take(50) {
            let key = sierra.as_be_bytes().as_slice();
            let rows = history
                .query_map([key], |row| {
                    Ok((row.get::<_, Option<i64>>(0)?, row.get::<_, Vec<u8>>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .map(|(block, casm)| {
                    let block = block.map_or("NULL".to_owned(), |b| b.to_string());
                    let casm = felt(&casm)?;
                    Ok(format!("{block}: {casm} ({})", gives_stored(sierra, casm)?))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let v2 = v2
                .query_row([key], |row| row.get::<_, Vec<u8>>(0))
                .optional()?
                .as_deref()
                .map(felt)
                .transpose()?
                .map(|h| -> anyhow::Result<String> {
                    Ok(format!("{h} ({})", gives_stored(sierra, h)?))
                })
                .transpose()?
                .unwrap_or_else(|| "none".to_owned());
            let declared = declared
                .query_row([key], |row| row.get::<_, Option<i64>>(0))
                .optional()?
                .flatten()
                .map_or("unknown".to_owned(), |b| b.to_string());
            let _ = writeln!(
                s,
                "| {sierra} | {declared} | {} | {v2} |",
                rows.join("<br>")
            );
        }
    }
    Ok(s)
}

/// Decodes a trie node as pathfinder stores it: bincode, with an edge's path
/// as bytes followed by its length in bits.
fn decode_node(data: &[u8]) -> anyhow::Result<StoredNode> {
    #[derive(bincode::Decode)]
    enum Serde {
        Binary {
            left: TrieStorageIndex,
            right: TrieStorageIndex,
        },
        Edge {
            child: TrieStorageIndex,
            path: Vec<u8>,
        },
        LeafBinary,
        LeafEdge {
            path: Vec<u8>,
        },
    }

    let path = |mut bytes: Vec<u8>| -> anyhow::Result<BitVec<u8, Msb0>> {
        let length = bytes.pop().context("Edge path length missing")?;
        let mut path = BitVec::from_vec(bytes);
        path.resize(usize::from(length), false);
        Ok(path)
    };
    let (node, _): (Serde, _) = bincode::decode_from_slice(data, bincode::config::standard())
        .context("Decoding a stored trie node")?;
    Ok(match node {
        Serde::Binary { left, right } => StoredNode::Binary { left, right },
        Serde::Edge { child, path: bytes } => StoredNode::Edge {
            child,
            path: path(bytes)?,
        },
        Serde::LeafBinary => StoredNode::LeafBinary,
        Serde::LeafEdge { path: bytes } => StoredNode::LeafEdge { path: path(bytes)? },
    })
}

/// The stored node right above a class's leaf.
enum Above {
    /// An edge node with `path` over the leaf.
    Edge { path: BitVec<u8, Msb0>, hash: Felt },
    /// A binary node over the leaf (on the `right` side or not) and its
    /// sibling, whose computed leaf is `sibling` if the class is known.
    Binary {
        right: bool,
        sibling: Option<Felt>,
        hash: Felt,
    },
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
    largest: Vec<LargestContract>,
    load_time: Duration,
    storage_tries_time: Duration,
    contracts_trie_time: Duration,
    classes_trie_time: Duration,
    writer_wait_time: Duration,
    writer_busy: Option<Duration>,
    storage_tries_nodes: usize,
    contracts_trie_nodes: usize,
    classes_trie_nodes: usize,
    /// Root of the contracts trie (the storage commitment).
    contracts_root: Felt,
    /// Root of the classes trie (the class commitment).
    class_root: Felt,
    /// The contracts trie root pathfinder stored, for the legacy scheme.
    stored_contracts_root: Option<Felt>,
    /// The classes trie root pathfinder stored, for the legacy scheme.
    stored_class_root: Option<Felt>,
    root: Felt,
    header_state_commitment: Felt,
}

/// Renders a stored root and whether it equals the computed one.
fn stored_cells(computed: Felt, stored: Option<Felt>) -> String {
    match stored {
        Some(stored) if stored == computed => format!("{stored} | match"),
        Some(stored) => format!("{stored} | MISMATCH"),
        None => "n/a | n/a".to_owned(),
    }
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
        let _ = writeln!(s, "| Load metadata | {} |", secs(self.load_time));
        let _ = writeln!(
            s,
            "| Storage tries (incl. reading storage) | {} |",
            secs(self.storage_tries_time)
        );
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
            "\n| Largest contract | Storage leaves | Storage trie seconds | Storage root | Stored \
             storage root | Check |\n|---|---|---|---|---|---|"
        );
        for c in &self.largest {
            let _ = writeln!(
                s,
                "| {} | {} | {} | {} | {} |",
                c.address,
                c.leaves,
                secs(c.time),
                c.root,
                stored_cells(c.root, c.stored_root)
            );
        }

        let _ = writeln!(
            s,
            "\n| Trie root | Computed | Stored by pathfinder | Check |\n|---|---|---|---|"
        );
        let _ = writeln!(
            s,
            "| Contracts trie | {} | {} |",
            self.contracts_root,
            stored_cells(self.contracts_root, self.stored_contracts_root)
        );
        let _ = writeln!(
            s,
            "| Classes trie | {} | {} |",
            self.class_root,
            stored_cells(self.class_root, self.stored_class_root)
        );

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
    use pathfinder_storage::{fake, StoredNode};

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

        let report = rebuild::<Legacy>(&db, None, FLUSH_NODES).unwrap();
        assert!(report.storage_leaves > 0);
        assert!(report.classes > 0);
        assert_eq!(report.root, report.header_state_commitment);
        assert_eq!(report.stored_contracts_root, Some(report.contracts_root));
        assert_eq!(report.stored_class_root, Some(report.class_root));
        assert!(!report.largest.is_empty());
        for contract in &report.largest {
            assert_eq!(contract.stored_root, Some(contract.root));
        }
        assert!(!report.to_markdown().contains("MISMATCH"));
        let report_root = report.root;

        // Blake2s gives a different root, and persisting writes every node,
        // also when it is written in many small subtrees.
        let out = dir.join("out.sqlite");
        let report = rebuild::<Blake2s>(&db, Some(&out), 3).unwrap();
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

        // Every stored inner node links to children whose hashes give its own,
        // so subtrees written separately were linked correctly.
        let storage = pathfinder_storage::StorageBuilder::file(out.clone())
            .migrate()
            .unwrap()
            .create_pool(NonZeroU32::new(1).unwrap())
            .unwrap();
        let mut connection = storage.connection().unwrap();
        let tx = connection.transaction().unwrap();
        let raw = rusqlite::Connection::open(&out).unwrap();
        let mut checked = 0;
        for table in ["trie_contracts", "trie_storage", "trie_class"] {
            let node = |index| match table {
                "trie_contracts" => tx.contract_trie_node(index),
                "trie_storage" => tx.storage_trie_node(index),
                _ => tx.class_trie_node(index),
            };
            let hash = |index| {
                match table {
                    "trie_contracts" => tx.contract_trie_node_hash(index),
                    "trie_storage" => tx.storage_trie_node_hash(index),
                    _ => tx.class_trie_node_hash(index),
                }
                .unwrap()
                .unwrap()
            };
            let mut stmt = raw.prepare(&format!("SELECT idx FROM {table}")).unwrap();
            let indices: Vec<i64> = stmt
                .query_map([], |row| row.get(0))
                .unwrap()
                .map(Result::unwrap)
                .collect();
            for index in indices {
                let index = TrieStorageIndex::new(u64::try_from(index).unwrap()).unwrap();
                let expected = match node(index).unwrap().unwrap() {
                    StoredNode::Binary { left, right } => {
                        Blake2sHash::hash(hash(left), hash(right))
                    }
                    StoredNode::Edge { child, path } => {
                        let mut length = [0u8; 32];
                        length[31] = path.len() as u8;
                        Blake2sHash::hash(hash(child), Felt::from_bits(&path).unwrap())
                            + Felt::from_be_bytes(length).unwrap()
                    }
                    StoredNode::LeafBinary | StoredNode::LeafEdge { .. } => continue,
                };
                assert_eq!(hash(index), expected, "{table} node {index:?}");
                checked += 1;
            }
        }
        assert!(checked > 0);

        // The classes check finds no difference, and finds a class whose
        // latest compiled class hash is not the one in the stored trie.
        let check = check_classes(&db).unwrap();
        assert!(
            check.contains("| Classes with a different leaf | 0 |"),
            "{check}"
        );
        assert!(
            check.contains("| Computed classes missing from the stored trie | 0 |"),
            "{check}"
        );
        let raw = rusqlite::Connection::open(&db).unwrap();

        // A declaration reverted by a reorg leaves a `casm_class_hashes` row
        // and clears the class's declaration block; it is not a leaf.
        let reverted = Felt::from_u64(0xdead);
        raw.execute(
            "INSERT INTO class_definitions (hash, block_number) VALUES (?, NULL)",
            [reverted.as_be_bytes().as_slice()],
        )
        .unwrap();
        raw.execute(
            "INSERT INTO casm_class_hashes (hash, block_number, compiled_class_hash) VALUES (?, \
             1, ?)",
            rusqlite::params![
                reverted.as_be_bytes().as_slice(),
                Felt::from_u64(9).as_be_bytes().as_slice()
            ],
        )
        .unwrap();
        let check = check_classes(&db).unwrap();
        assert!(
            check.contains("| Computed classes missing from the stored trie | 0 |"),
            "{check}"
        );
        assert_eq!(
            rebuild::<Legacy>(&db, None, FLUSH_NODES).unwrap().root,
            report_root
        );

        let (sierra, casm): (Vec<u8>, Vec<u8>) = raw
            .query_row(
                "SELECT hash, compiled_class_hash FROM casm_class_hashes LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        raw.execute(
            "INSERT INTO casm_class_hashes (hash, block_number, compiled_class_hash) VALUES (?, \
             1000000, ?)",
            rusqlite::params![sierra, Felt::from_u64(7).as_be_bytes().as_slice()],
        )
        .unwrap();
        let check = check_classes(&db).unwrap();
        assert!(
            check.contains("| Classes with a different leaf | 1 |"),
            "{check}"
        );
        assert!(
            check.contains(&format!("{} (yes)", felt(&casm).unwrap())),
            "{check}"
        );
        assert!(
            check.contains(&format!("1000000: {} (no)", Felt::from_u64(7))),
            "{check}"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The bottom-up builder gives the same root and nodes as pathfinder's
    /// [MerkleTree].
    #[test]
    fn builder_matches_merkle_tree() {
        use pathfinder_merkle_tree::tree::MerkleTree;

        struct NoStorage;

        impl pathfinder_merkle_tree::storage::Storage for NoStorage {
            fn get(&self, _: TrieStorageIndex) -> anyhow::Result<Option<StoredNode>> {
                Ok(None)
            }

            fn hash(&self, _: TrieStorageIndex) -> anyhow::Result<Option<Felt>> {
                Ok(None)
            }

            fn leaf(
                &self,
                _: &bitvec::slice::BitSlice<u8, bitvec::prelude::Msb0>,
            ) -> anyhow::Result<Option<Felt>> {
                Ok(None)
            }
        }

        for count in [1u64, 2, 3, 10, 1000] {
            // Spread keys, plus neighbours and both ends of the key space.
            let mut leaves: Vec<(Felt, Felt)> = (0..count)
                .map(|i| {
                    let key = from_core(Blake2Felt252::hash_single(&CoreFelt::from(i)));
                    (path_key(key), Felt::from_u64(i + 1))
                })
                .collect();
            if count > 3 {
                leaves[0].0 = Felt::ZERO;
                leaves[1].0 = Felt::from_u64(1);
                let mut max = [0xff; 32];
                max[0] = 0x07;
                leaves[2].0 = Felt::from_be_bytes(max).unwrap();
            }

            let mut tree = MerkleTree::<PedersenHash, 251>::empty();
            for (key, value) in &leaves {
                tree.set(&NoStorage, key.view_bits().to_bitvec(), *value)
                    .unwrap();
            }
            let expected = tree.commit(&NoStorage).unwrap();

            let (root, nodes) =
                build_trie::<PedersenHash>(leaves, Trie::Storage, None, FLUSH_NODES).unwrap();
            assert_eq!(root, expected.root_commitment, "{count} leaves");
            assert_eq!(nodes, expected.nodes_added.len(), "{count} leaves");
        }
    }
}
