"""Bind the supplied C4 document and a concrete source-only implementation.

Preparation reads existing documentary/JSON metadata and source code. It
does not map source arrays, deserialize a model, run autograd or contact a
provider. The new scientific source computation remains behind its grant.
"""
from datetime import datetime, timezone
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pollux.quality_recovery.c4 import OUTLINE_SHA256, SOURCE_SCOPE
from pollux.quality_recovery.c4.source_admission import fp, read, write
from pollux.quality_recovery.c4.source_contracts import require
from pollux.quality_recovery.exploratory.c0_contracts import owners

CFG = ROOT/"configs/quality_recovery/c4_20261203_r1"
REPORT = ROOT/"reports/quality_recovery/c4_20261203"
OLD = ROOT/"configs/quality_recovery/c3_20261130_r1"
OLD_REPORT = ROOT/"reports/quality_recovery/c3_20261130"
OUTLINE = "docs/reference/POLLUX_C4_MOTION_ACTION_CLOSED_LOOP_RECOVERY_AND_FINAL_QUALIFICATION_v1.2_INDEPENDENT_FINAL_EN.md"


def text(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        f.write(value)


def main(*, refresh_ungranted=False):
    CFG.mkdir(parents=True, exist_ok=True)
    (CFG/"owner_decisions").mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    if (CFG/'SOURCE_SETUP_RESOURCE_PACKET.json').exists():
        require(refresh_ungranted, 'Existing packet is immutable unless an explicit ungranted preparation refresh is selected')
        original_grant = read(CFG/'owner_decisions/SOURCE_SETUP.json')
        require(original_grant['status'] == 'NOT_GRANTED' and not original_grant.get('raw_reply'),
            'Never revise an approved packet or decision')
        history = CFG/'pregrant_history'
        history.mkdir(exist_ok=True)
        number = 1
        while (history/f'revision_{number:02}').exists():
            number += 1
        save = history/f'revision_{number:02}'
        save.mkdir()
        previous = {}
        for p in [CFG/'C4_REFERENCE_PROVENANCE.json', CFG/'SOURCE_SETUP_CODE_BINDING.json',
            CFG/'SOURCE_SETUP_RESOURCE_PACKET.json', CFG/'owner_decisions/SOURCE_SETUP.json',
            REPORT/'C4_CURRENT_STATUS.json', REPORT/'C4_SCIENTIFIC_REVIEW_AND_EXACT_SOURCE_DECISION_EN.md']:
            if p.exists():
                name = ('OWNER_' if p.parent.name == 'owner_decisions' else '')+p.name
                with (save/name).open('xb') as f:
                    f.write(p.read_bytes())
                require(fp(save/name) == fp(p), 'Exact ungranted predecessor copied before replacement')
                previous[p.relative_to(ROOT).as_posix()] = fp(p)
                p.unlink()
        write(save/'PRESERVATION_RECEIPT.json', dict(status='UNGRANTED_PREPARATION_ONLY_PRESERVED',
            files=previous, reason='Tighten code/clock/role-budget enforcement before asking for any source authorization',
            scientific_design_changed=False, source_attempts=0, GPU_jobs=0))
    b = (ROOT/OUTLINE).read_bytes()
    require(fp(ROOT/OUTLINE)["sha256"] == OUTLINE_SHA256, "Exact supplied C4 v1.2 attachment")
    embedded = []
    for title, length, expected in [
        ("# POLLUX C4 \u2014 Complete Motion & Action Recovery | v1.1 FINAL PROPOSED", 67918,
         "2bf5c05ddc31f4f4f414603a96b4522a35211ffbefbaf3115139564f2223b48d"),
        ("# POLLUX \u2014 C4: Motion- and Action-Faithful Closed-Loop Dynamics Recovery", 46059,
         "684b962684baf9aea970c5a8374388eb1e18a56b4051776e1c651513ddbf5205")]:
        offset = b.find(title.encode())
        require(offset >= 0 and hashlib.sha256(b[offset:offset+length]).hexdigest() == expected,
                "Exact byte-for-byte embedded C4 predecessor")
        embedded.append(dict(bytes=length, offset=offset, sha256=expected, exact=True))
    old = read(OLD/"C3_TAIL_RECOVERY2_LIVE_RESOURCE_PACKET.json")
    input_identities = dict(old["input_identities"])
    governing = {}
    for name, want in input_identities.items():
        if name.startswith("docs/reference/"):
            require(fp(ROOT/name) == want, "Immutable governing reference: "+name)
            governing[name] = want
    final_receipt = read(OLD_REPORT/"C3_FINAL_CURRENT_COMPLETION_RECEIPT_EN_20261203.json")
    require(final_receipt["status"] == "C3_COMPLETE_EXECUTION_AND_DELIVERY_SCIENTIFIC_NO_UPGRADE"
        and final_receipt["retained_global_updates"] == 8192
        and final_receipt["scientific_tier"] == "NO_UPGRADE", "C3 is already actually closed negative")
    report_path = ROOT/final_receipt["final_report"]
    report = report_path.read_bytes()
    require(fp(report_path) == final_receipt["final_report_identity"], "Actual sealed C3 report identity")
    crlf = report.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    supplied_sha = "647a1c429a83d32d2995a5cb27cdef94f644ee96fd97b08a11e5227b545d62e8"
    require(len(crlf) == 2193173 and hashlib.sha256(crlf).hexdigest() == supplied_sha,
            "Supplied C3 documentary report is precisely the Windows line-ending variant")
    lineage = dict(status="ACTUAL_DOCUMENT_AND_NATIVE_METADATA_BINDING_NOT_NEW_SCIENTIFIC_EXECUTION",
        UTC=datetime.now(timezone.utc).isoformat(), outline=OUTLINE, outline_identity=fp(ROOT/OUTLINE),
        embedded_predecessors=embedded, governing_references=governing,
        native_C3_report=dict(path=report_path.relative_to(ROOT).as_posix(), **fp(report_path)),
        supplied_documentary_variant=dict(bytes=len(crlf), sha256=supplied_sha, cause="LF_TO_CRLF_ONLY",
            original_native_bytes_unmodified=True, recovered_report_written=False),
        C3_terminal="C3_COMPLETE_PARTIAL_OR_NO_UPGRADE", scientific_tier="NO_UPGRADE",
        C0_presentation_default=True, R4_adopted=True, new_stage_granted=False)
    write(CFG/"C4_REFERENCE_PROVENANCE.json", lineage)
    # These extra entries are documentary metadata, not new source archives.
    lineage_path = ".cache/quality_recovery/exploratory_20261125_pregrant_v101/EX_B_PROTOCOL.json"
    additions = [OUTLINE, lineage_path,
        "configs/quality_recovery/c0_20261127_main_pregrant/PROTOCOL.json",
        "reports/quality_recovery/c3_20261130/OBLIGATIONS_LEDGER_THROUGH_C3_FINAL.csv",
        final_receipt["final_report"],
        "reports/quality_recovery/c3_20261130/C3_FINAL_CURRENT_COMPLETION_RECEIPT_EN_20261203.json",
        "reports/quality_recovery/c3_20261130/C3_FINAL_DELIVERY_AND_TERMINAL_SEAL.json"]
    for name in additions:
        input_identities[name] = fp(ROOT/name)
    c0 = read(ROOT/"configs/quality_recovery/c0_20261127_main_pregrant/PROTOCOL.json")
    input_identities[c0["source_evaluation_path"]] = fp(ROOT/c0["source_evaluation_path"])
    # Read only index syntax to price original ownership metadata visits. No
    # source-array values or new eligibility/quality results are computed.
    index = read(ROOT/old["index_path"])["rows"]
    owner_metadata_visits = sum(len(owners(row)) for row in index
        if Fraction(row["sampling_probability_rational"]) > 0)
    old_binding = read(OLD/"C3_TAIL_RECOVERY2_LIVE_CODE_BINDING.json")
    code = dict(old_binding["files"])
    for name, want in code.items():
        require(fp(ROOT/name) == want, "Preserve actual C3 90-file execution graph: "+name)
    for p in (ROOT/"pollux/quality_recovery/c4").glob("*.py"):
        code[p.relative_to(ROOT).as_posix()] = fp(p)
    for name in ["scripts/c4_source_setup.py", "scripts/c4_source_software_checks.py",
                 "scripts/c4_prepare_source_decision.py", "tests/test_c4_source_contracts.py"]:
        code[name] = fp(ROOT/name)
    binding_path = CFG/"SOURCE_SETUP_CODE_BINDING.json"
    write(binding_path, dict(status="PINNED_SOURCE_ONLY_IMPLEMENTATION_NOT_A_GRANT", files=code,
        inherited_C3_files=90, C3_code_changed=False, new_external_code_copied=False))
    software_path = sorted((ROOT/".cache/quality_recovery/c4_20261203_r1/preparation").glob('PUBLIC_SOFTWARE_*.json'))[-1]
    software = read(software_path)
    require(software["status"] == "PASS" and software["test_count"] == 55
        and not software["neural_framework_imports"], "Actual relevant public software assertions")
    for name, want in software['code_identities'].items():
        require(fp(ROOT/name) == want, 'Current software evidence matches the source implementation: '+name)
    arrays = [old["source_dir"]+"/"+name for name in
        ("FIT_RGB.npy", "FIT_BALL_MASK_PACKED.npy", "EVAL_OBJECT_MASKS_PACKED.npy")]+[old["cache_path"]]
    n = len(input_identities)
    resource = dict(status="PROPOSED_NOT_GRANTED", scope=SOURCE_SCOPE, candidate="C4_v1.2",
        outline_path=OUTLINE, outline_sha256=OUTLINE_SHA256,
        source_dir=old["source_dir"], cache_path=old["cache_path"], index_path=old["index_path"],
        schedule_path=old["schedule_path"], registry_path=old["registry_path"],
        event_units_path=old["event_units_path"], native_lineage_path=lineage_path,
        object_knowledge_path=".cache/quality_recovery/r02_20261130_r1/setup01/source/R4_OWNER_NONOBJECT_SUPPORT.json",
        inherited_ledger_path="reports/quality_recovery/c3_20261130/OBLIGATIONS_LEDGER_THROUGH_C3_FINAL.csv",
        inputs=input_identities, array_paths=arrays,
        input_hash_status="Existing sealed expected identities; verify every byte before AND after the newly granted source admission",
        code_binding_path=binding_path.relative_to(ROOT).as_posix(), code_binding_identity=fp(binding_path),
        software_receipt_path=software_path.relative_to(ROOT).as_posix(), software_receipt_identity=fp(software_path),
        device="CPU", CPU_cores=1, threads=1, hard_seconds=300,
        analysis_seconds=240, verification_seconds=45, final_closure_seconds=15,
        worker_compute_seconds=285, worker_memory_bytes=2*1024**3,
        supervisor_memory_bytes=128*1024**2, output_bytes=256*1024**2,
        attempts=1, retries=0, resumes=0,
        caps=dict(input_file_SHA256_passes=2*n, logical_array_loads=4,
            input_read_open_events=4*n+32, owner_status_checks=22343,
            window_ownership_checks=19246, source_owner_window_checks=owner_metadata_visits,
            event_owner_window_checks=78, transition_owner_rows=22343,
            ordinary_draws_checked=32768, effective_batch_object_denominator_checks=8192,
            unique_pairs_checked=39,
            unique_pair_generated_source_steps=1248,
            pair_RGB_frame_reads=1326, pair_temporal_previous_RGB_reads=1170,
            saved_schedule_events_checked=512, output_file_SHA256_passes=20),
        authority_hash_counters=dict(code_file_SHA256_passes=2*len(code),
            code_binding_SHA256_passes=2, packet_SHA256_passes=3,
            owner_grant_SHA256_passes=1),
        source_scope="Existing four projected source/cache arrays and pinned JSON ownership/state receipts only",
        required_new_support=["all three independently normalized object token regions",
            "original exact 31 positive and 8 null pair units", "all three pairID supports",
            "all three signed-delta supports", "all three signed temporal supports",
            "full fixed paired schedule coverage", "full-canonical-key finite source ambiguity and exposure"],
        new_source_masks="Only derive the precisely adopted previous/current union and one dilation from original verified cores; no new segmentation labels",
        output_root=".cache/quality_recovery/c4_20261203_r1/source01",
        forbidden=dict(weights_deserialized=0, model_initializations=0, neural_forwards=0,
            autograd_calls=0, optimizer_updates=0, GPU_jobs=0, native_archive_loads=0,
            ROM_calls=0, simulator_calls=0, new_sources=0, DEV_reads=0, FINAL_reads=0,
            provider_calls=0, private_uploads=0, public_uploads=0, external_transfers=0),
        additional_GPU_reservation_granted=False, inherited_device_planning_seconds=64146.832,
        C4_proposed_future_device_reservation_seconds=24000,
        future_C4_cumulative_device_reservation_if_separately_granted=88146.832,
        new_stage_main_execution_granted=False,
        next_boundary="Return actual source qualification. Neural fixtures, source transfer, two-T4 prefit and retained C4 require the complete separately costed implementation/resource packet.")
    packet_path = CFG/"SOURCE_SETUP_RESOURCE_PACKET.json"
    write(packet_path, resource)
    write(CFG/"owner_decisions/SOURCE_SETUP.json", dict(status="NOT_GRANTED", scope=SOURCE_SCOPE,
        packet_identity=fp(packet_path), explicit_C4_v12_scientific_design_adopted=False,
        raw_reply=None, retained_training_authorized=False))
    write(REPORT/"C4_CURRENT_STATUS.json", dict(status="C4_SOURCE_IMPLEMENTATION_READY_AWAITING_EXACT_SOURCE_ONLY_GRANT",
        outline_identity=fp(ROOT/OUTLINE), source_packet_identity=fp(packet_path),
        actual_public_software_assertions=55, actual_private_source_admission="NOT_RUN",
        C4_neural_calls=0, C4_autograd_calls=0, C4_retained_updates=0, C4_provider_calls=0,
        C3_closed_negative=True, C0_default=True, R4_adopted=True,
        new_auxiliary_support="NOT_MEASURED", full_gradient_viability="NOT_MEASURED",
        C4_resource_feasibility="NOT_MEASURED", C4_scientific_quality="NOT_MEASURED"))
    packet_id = fp(packet_path)
    human = f"""# C4 v1.2: scientific review, concrete preparation and exact source-only owner decision

Prepared 3 December 2026, Asia/Riyadh. **C4 is NOT_GRANTED and has not been trained.** The supplied document is archived unchanged ({len(b):,} bytes, SHA-256 `{OUTLINE_SHA256}`). Its embedded v1.1 and v1.0 byte identities both match. This is an evidence review and a runnable resource decision, not another execution outline or replacement master.

## Scientific recommendation and its limits

The proposed single C4 package is a defensible next hypothesis for the measured C3 failure. C3 completed 8,192 updates, but its persistent-target teacher accuracy was 93.95%, changed-target accuracy 25.24%, and marked-target accuracy 35.28%. C3 final positive-action assignment gain was 0.000006345285270263855 and signed effect improvement 0.000008563532360961455, both far below the unchanged original gates. Its source-true R4 reconstruction was much better than predicted-code reconstruction. These existing measurements support addressing the predictor's use of action and generated context while preserving R4. They do not uniquely identify the cause, prove that every five-frame history determines the future, or guarantee that the proposed fixed losses will improve a trained model.

The one proposed v1.2 treatment remains exactly the supplied package: C3 terminal warm start with a fresh fixed optimizer, independently normalized ball/player/opponent token CE, full-gradient hard-forward paired closed-loop training, signed between-arm RGB supervision, source-qualified latent assignment hinges, and the signed consecutive-frame temporal term. The existing architecture, FP32, 8,192 updates, ordinary schedule, original A8 gates and stricter prospective preservation guards remain unchanged. The loss coefficients are prospective choices; no isolated causal benefit or optimal coefficient is claimed.

The highest-value first operation is to establish whether lawful existing targets actually support ALL those losses. In particular the opponent ranking and temporal terms cannot be assumed nonempty; the old 47/16 sampled-window counts are not unique pairs. Source failure must be reported rather than replacing an objective or inventing targets. Gradient/route feasibility then requires its specifically priced neural reference; the public assertions below do not establish it.

## Relevant primary-source review

[CoCo](https://arxiv.org/html/2608.04653v1) describes action-insensitive statistical shortcuts and counterfactual consistency. This supports examining matched action differences, without importing its inverse-action or mirroring assumptions. [CGSReg](https://arxiv.org/html/2607.15142v1) reports task-critical object failures in Pong and mixed architecture-dependent benefits from regional supervision; region reconstruction alone is not a complete dynamics repair. [AIM](https://arxiv.org/abs/2610.27387) emphasizes action-informative source coverage under its stated assumptions; the planned finite history check is not a population information estimate or authorization for new collection. [DiffWAM](https://arxiv.org/abs/2611.19904) learns consecutive visual differences using a different multi-expert architecture; it motivates a change signal, not this particular coefficient or estimator. [Self Forcing's official implementation](https://github.com/guandeh17/Self-Forcing) is relevant to generated-context training, but its gradient/cache policy is not copied as a replacement for C4's full-BPTT requirement. The actual pinned PyTorch runtime, explicit causal masks, correctly scoped dropout and reducer-safe outer forward remain engineering admission requirements.

## Completed documentary and implementation work

1. The five governing Master/Stage01/R01/R02/C3 raw document identities were verified. Both embedded C4 predecessor documents are byte-identical to their declared hashes.
2. The C4 review's C3 report identity was reconciled exactly. Native report: 2,183,842 bytes, SHA-256 `829a237b64da2cec637c950a0f5be41e865db98567f230b5d50012ac5966be41`. Replacing only LF with CRLF yields exactly 2,193,173 bytes and SHA-256 `647a1c429a83d32d2995a5cb27cdef94f644ee96fd97b08a11e5227b545d62e8`. No native artifact was edited or reconstructed.
3. The exact C3 90-file execution graph is preserved. New C4 files implement source-core status checks, previous/current unions with one clipped dilation, row-major tile ownership, source-only pairID eligibility, fixed hierarchical family/parent/pair cycles, full causal-history byte keys and finite-multiset ambiguity reduction.
4. Original duplicate-owner metadata is retained. A canonical deduplicated window may name another root; event supervision resolves the actual registered owner through the original ownership proof rather than substituting an equal image or code. The fixed ordinary sampler is unchanged.
5. **55 public synthetic software assertions passed**, including null/unknown/absence handling, border clipping, vacated locations, RGB/latent alias exclusions, fixed pair cadence and full coverage, temporal sign arithmetic, and refusal of an old or changed grant. No private array, weight, neural framework, autograd call, GPU job or provider API was used by those checks. This is software evidence, not source qualification or model improvement.
6. The first public software invocation failed seven authority-fixture setups and their cleanup because Windows sandbox `TemporaryDirectory` produced inaccessible temporary ACLs. Those failures are preserved in `PUBLIC_SOFTWARE_01.json`; all other assertions completed. Fixtures were moved to normally created workspace directories; 49 then 52 assertions passed. A further pregrant review found an overly restrictive between-arm object check: it required a nonempty object region on each arm rather than independently known states on both and a nonempty union. Existing R01 documentary tables explicitly include known-absent opponent frames. The corrected source contract preserves truthful absence on one arm when the other has a visible object, still excludes unknown states, and excludes two empty arms. Three targeted assertions bring the total to 55. No additional source scan, neural call, resource ceiling or scientific objective was added. Original source code and ungranted packet histories are preserved; the current packet supersedes the earlier fd0c6d0f... proposal. All receipts remain in the same preparation directory, and the final receipt binds the exact tested source bytes. No scientific source attempt was consumed or retried.
7. A runnable source-only worker uses the existing Windows parent-owned job and 2 GiB process limit, one-CPU affinity, a 128 MiB supervisor, explicit operation/storage/time limits, restricted IO, zero network/provider access, single-attempt creation and final seals. Actual source analysis has **NOT_RUN**.

## Exact proposed owner decision

Packet: `configs/quality_recovery/c4_20261203_r1/SOURCE_SETUP_RESOURCE_PACKET.json`.

**Packet SHA-256: `{packet_id['sha256']}`. Size: {packet_id['bytes']:,} bytes.**

| Limit | Exact proposed bound |
|---|---:|
| Device | CPU, one core and one thread |
| Whole attempt | 300 seconds |
| Analysis / saved verification / closure | 240 / 45 / 15 seconds, all inside 300 |
| Worker memory / supervisor memory | 2 GiB / 128 MiB |
| New private outputs | 256 MiB |
| Attempts / retries / resumes | 1 / 0 / 0 |
| Pinned existing inputs / full input hash passes | {n} / {2*n} |
| Existing projected arrays mapped | 4 |
| Canonical owner statuses / index rows | 22,343 / 19,246 |
| Original lawful owner-window metadata views | {owner_metadata_visits:,} |
| Event-owner windows / new transition-owner rows | 78 / 22,343 |
| Original ordinary schedule checks | 32,768 |
| Unique registered source pairs | 39 maximum: 31 positive and eight null |
| Generated-source arm-step occurrences inspected | at most 1,248 |
| Current/anchor RGB frame views / previous temporal RGB views | at most 1,326 / 1,170 |
| Frozen paired schedule | 512 events, 1,024 pairs, 2,048 arm occurrences |
| Retained auxiliary horizon exposure planned | actual sum of registered horizons, at most 32,768 frames |
| Model loads / forward / autograd / optimizer / GPU | all zero |
| Provider calls / transfer / new sources / ROM / DEV / FINAL / publication | all zero |

Authority validation additionally checks the frozen code map twice (parent and child): {2*len(code)} code-file hashes, two code-binding hashes, three resource-packet hashes and one owner-grant hash. They are distinct from the {2*n} input hashes. The exact input list and all ceilings are in the packet. Whole-attempt time includes imports, analysis, saving, verification, failure and sealing. Output contains original-core-derived transition regions, the fixed pair schedule, complete source support and ambiguity receipts; it is not an additional experiment or a source relabelling.

Requested acceptance is the prospective adoption of the exact supplied C4 v1.2/N1-N9 design **plus this source-only computation**. It does not authorize a neural reference, new transfer, Kaggle allocation, retained training, extension or fallback. Source qualification must establish nonempty lawful token, pairID, temporal and signed-delta support for every required object and preserve all registered units. Existing C3 grants are closed. The proposed later 24,000 device-second C4 reservation and cumulative 88,146.832 device-seconds remain **NOT_GRANTED**, and no live quota or runtime estimate is asserted.

Why a new decision is necessary: C4 Section00 requires “explicit prospective owner approval” and N9 requires an “exact packet” for the revised objective/source/integrity. The attachment itself labels the stage NOT_GRANTED. The fresh computation concerns new losses and source predicates that C3 never admitted. Existing owner permission for C3's longer tail was specific to its closed route.

## Measured, derived, proposed and unmeasured

**Directly verified now:** attached/reference bytes, exact documentary line-ending equivalence, unchanged C3 code identities, public software assertions and metadata-only operation pricing. **Existing measured evidence:** the sealed C3/R4 results cited above. **Derived:** percentages and finite upper operation counts from those existing records. **Proposed:** the supplied fixed C4 objective and source-only resource bounds. **NOT_MEASURED:** actual new source eligibility, unique qualified C4 pool/horizon distribution, history alias ceiling, full-horizon model gradients/cancellation, numerical warm-start parity, two-T4 speed/memory, all retained C4 outputs and A8/guard results. No gate is marked passed by a prepared implementation.

Machine-readable provenance and every original requirement remain accessible by their existing identities. C3 remains a completed NO_UPGRADE, R4 remains adopted and C0 remains the presentation default. No C4 scientific result or automatic C5 follows this preparation.
"""
    text(REPORT/"C4_SCIENTIFIC_REVIEW_AND_EXACT_SOURCE_DECISION_EN.md", human)
    print(json.dumps(dict(status="C4_SOURCE_DECISION_READY_NOT_GRANTED", inputs=n,
        metadata_owner_visits=owner_metadata_visits, code_files=len(code),
        packet_identity=packet_id, public_tests=55, neural_calls=0, private_arrays_mapped=0,
        report=(REPORT/"C4_SCIENTIFIC_REVIEW_AND_EXACT_SOURCE_DECISION_EN.md").relative_to(ROOT).as_posix())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-ungranted', action='store_true')
    main(refresh_ungranted=parser.parse_args().refresh_ungranted)
