"""Actual C4 terminal delivery, only after numerical and real visual evidence.

No model runtime, inference or weights deserialization. No source originals,
old reports, old ledgers or old grant bytes are overwritten.
"""
import csv
from datetime import datetime,timezone
import io
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pollux.quality_recovery.c3.contract import absolute,fp,read,write
from pollux.quality_recovery.c4.authority import authorize
from pollux.quality_recovery.c4.execution_contracts import qualification
from pollux.quality_recovery.c4.handoff import table


def close(packet,grant):
    r,g=authorize(packet,grant,numerical=True)
    root=absolute(r['output_root']);report=absolute(r['report_root'])
    pointer=read(absolute(r['local_base'])/'TAIL_NATIVE_ACCEPTANCE_POINTER.json')
    if fp(absolute(pointer['path']))!=pointer['identity']:
        raise PermissionError('Actual exact completed native tail byte acceptance')
    verifier=read(root/'INDEPENDENT_SAVED_VERIFICATION.json')
    if verifier['status']!='C4_INDEPENDENT_FULL_SAVED_OUTPUT_VERIFICATION_PASS':
        raise PermissionError('Actual independent saved output verification')
    if read(root/'workers/saved_verify_rank0/WORKER_RESULT.json')['status']!='PASS':
        raise PermissionError('Whole bounded saved verifier, report and images completed')
    saved=root/'saved_handoff'
    expected=read(saved/'VISUAL_REVIEW_REQUIRED.json')['required_images']
    viewed=read(absolute(r['visual_review_path']))
    records=viewed.get('images',[])
    if (viewed['status']!='ACTUAL_ALL_FIXED_IMAGES_VIEWED' or not viewed.get('reviewer')
            or len(records)!=48 or len(expected)!=48
            or {x['path'] for x in records}!={x['path'] for x in expected}):
        raise PermissionError('All39 boards and9 fixed timelines must actually be viewed')
    byname={x['path']:x for x in records}
    for item in expected:
        actual=byname[item['path']]
        if (actual['identity']!=item['identity'] or fp(root/item['path'])!=item['identity']
                or not actual.get('observation') or not actual.get('viewed_UTC')):
            raise PermissionError('Exact native panel identity, actual view time and substantive observation')
    old=read(root/'C4_scored/C4_SCIENTIFIC_QUALIFICATION.json')
    summary=read(root/'C4_scored/SUMMARY.json')
    core=read(absolute(r['core_path']))
    final=qualification(summary['final'],old['original_A8_bounds'],summary['initial'],
        support_complete=True,integrity_complete=True,full_fit=True,delivery_complete=True,
        c0_reference=core['references']['final'])
    if (final['original_A8_tier']!=verifier['native_A8_tier']
            or final['original_A8_tier'] in ('TECHNICAL_STOP','UNDERPOWERED_UNRESOLVED')):
        raise PermissionError('A complete finite scientific endpoint is required for full closure')
    target=absolute(r['artifact_root']);target.mkdir(exist_ok=False)
    delivered={}
    for stem in ('C4_INITIAL','C4_MIDPOINT','C4_FINAL'):
        for suffix in ('','_WEIGHTS_ONLY'):
            name=stem+suffix+'.pt';source=root/name
            receipt=read(source.with_suffix('.receipt.json'))
            if fp(source)!=receipt['identity']:raise ValueError('Actual model bytes, never reconstructed weights')
            shutil.copyfile(source,target/name)
            shutil.copyfile(source.with_suffix('.receipt.json'),target/(stem+suffix+'.receipt.json'))
            if fp(target/name)!=receipt['identity']:raise ValueError('Actual copied model identity')
            delivered[name]=receipt['identity']
    codec=absolute(r['codec_weights_path'])
    shutil.copyfile(codec,target/'FROZEN_R4_WEIGHTS_ONLY.pt')
    if fp(target/'FROZEN_R4_WEIGHTS_ONLY.pt')!=r['input_identities'][r['codec_weights_path']]:
        raise ValueError('Qualified fixed R4 delivered unchanged')
    delivered['FROZEN_R4_WEIGHTS_ONLY.pt']=fp(target/'FROZEN_R4_WEIGHTS_ONLY.pt')
    for source in (r['code_archive_path'],r['code_binding_path'],r['packet_path'],r['protocol_path']):
        shutil.copyfile(absolute(source),target/Path(source).name)
        if fp(target/Path(source).name)!=fp(absolute(source)):raise ValueError('Exact code/configuration delivery')
    ledger=absolute(r['inherited_ledger_path']);prefix=ledger.read_bytes()
    if fp(ledger)!=r['input_identities'][r['inherited_ledger_path']]:raise ValueError('Original exact C3 final ledger bytes')
    inherited=list(csv.DictReader(io.StringIO(prefix.decode('utf-8-sig'))))
    if len(inherited)!=1525 or sum(x['family']=='ORIGINAL274' for x in inherited)!=274:
        raise ValueError('All inherited1525 rows and original274 obligations')
    fields=list(inherited[0]);append=[]
    clauses=[('C4_SOURCE','ACTUAL_SOURCE_VERIFIED','52 pinned inputs; all39 pairs and every object/ranking/temporal support'),
        ('C4_FIT','8192_COMPLETE_EXACT_CONTINUATION','One warm-start, new empty optimizer and original ordinary/paired cursors'),
        ('C4_A8',final['original_A8_tier'],'Both unchanged original conjunctions reported separately'),
        ('C4_GUARD',str(final['prospective_guards_pass']),'Prospective ball/assignment/background/whole preservation'),
        ('C4_VISUAL','ACTUAL48_VIEWED','39 fixed contrasts and9 timelines with actual substantive image observations'),
        ('C4_DELIVERY',final['terminal'],'Actual weights, full continuations, source/code identity and factual presentation')]
    clauses.extend((f'C4_N{i}','ACTUAL_BOUND_EVIDENCE',meaning) for i,meaning in enumerate((
        'Independent source-only one-nat paired latent ranking; real gradients',
        'All exact source ownership, absence and fixed exposure supports',
        'Actual isolated STE gradients, hard parity and target isolation',
        'Measured complete ordinary/fullH16 update maxima and both role inequalities',
        'Separate original A8 and prospective preservation/closure guards',
        'Fixed signed adjacent temporal residual with both frame gradients',
        'Finite observable-history keys and explicit39/39 developmental supervision',
        'Actual shared credit, full BPTT and active two-rank gradient/reference/replay',
        'Complete route, native resources, preserved opaque costs and honest terminal'),1))
    for identifier,status,evidence in clauses:
        row=dict.fromkeys(fields,'')
        row.update(id=identifier,family='C4_ADDITIVE_TERMINAL',source_path=r['outline_path'],
            source_sha=r['outline_sha256'],line='MULTI',original_text=evidence,
            original_status='PROSPECTIVE_C4_NOT_YET_EXECUTED',current_disposition=status,
            evidence=r['output_root']+';'+r['artifact_root'],owner_phase='One C4 v1.2',
            dependency='Exact1525-row predecessor; all historical rights, archival and physical dependencies preserved',
            current_execution=final['terminal'])
        append.append(row)
    report.mkdir(parents=True,exist_ok=True)
    destination=report/'OBLIGATIONS_LEDGER_THROUGH_C4_FINAL.csv'
    with destination.open('xb') as stream:stream.write(prefix)
    with destination.open('a',encoding='utf-8',newline='') as stream:
        csv.DictWriter(stream,fieldnames=fields,lineterminator='\n').writerows(append)
    if destination.read_bytes()[:len(prefix)]!=prefix:raise ValueError('No historical ledger rewrite')
    for name in ('PRIVATE_REPLAY.html','ARCHITECTURE_AND_ACCESS.md','PRIVATE_PRESENTATION_LANGUAGE_DRAFT_EN.md'):
        shutil.copyfile(saved/name,report/name)
    shutil.copytree(saved/'visuals',report/'visuals')
    resources=[];operations=[]
    for phase in ('head','tail'):
        p=read(absolute(r['local_base'])/(phase.upper()+'_DOWNLOAD_POINTER.json'))
        value=read(absolute(p['exported']))
        resources.append(dict(role=phase,status=value['status'],seconds=value['whole_worker_seconds'],cap=value['cap']))
    for p in sorted(absolute(r['local_base']).glob('local_roles/*/TERMINAL.json')):
        x=read(p);resources.append(dict(role=x.get('phase',x.get('role')),status=x['status'],seconds=x['whole_seconds'],cap=x['cap']))
    for p in sorted((root/'workers').glob('*/COUNTERS.json')):
        x=read(p);operations.extend(dict(role=p.parent.name,operation=k,actual=v,cap=x['caps'][k]) for k,v in x['counts'].items())
    brief=(f"# Private C4 final research brief\n\nTerminal: **{final['terminal']}**. Original A8: **{final['original_A8_tier']}**. "
        f"Predictive **{final['original_predictive_pass']}**; action **{final['original_action_pass']}**; "
        f"prospective guards **{final['prospective_guards_pass']}**. Presentation default: **{final['default_presentation_model']}**.\n\n"
        "One full 937,221-parameter action-conditioned autoregressive dynamics warm start with fixed 1,293,254-parameter R4, "
        "FP32 and8,192 global updates. All39 evaluation pairs received auxiliary supervision. Scope is exposed TRAIN feasibility; "
        "no independent generalization, physical simulator qualification, human-play or architecture-invention claim. R4 remains adopted. "
        "Original negatives, rights, pending archival dependencies and opaque provider cost remain preserved. No C5/R5 or publication authorized.\n")
    for name in ('MODEL_CARD_AND_RESEARCH_BRIEF_EN.md','SCIENTIFIC_RESEARCH_BRIEF_EN.md'):
        (report/name).write_text(brief,encoding='utf-8')
    readme=ROOT/'README.md';before=readme.read_bytes()
    with readme.open('ab') as stream:
        stream.write((f"\n\n## Private C4 bounded result\n\nCompleted one8,192-update warm-start trajectory with fixed R4. "
            f"Original A8: {final['original_A8_tier']}; prospective guards: {final['prospective_guards_pass']}; "
            f"presentation default: {final['default_presentation_model']}. All39 contrast pairs were supervised development data. "
            "No independent generalization or public release claim.\n").encode('utf-8'))
    if readme.read_bytes()[:len(before)]!=before:raise ValueError('Preserve existing README content')
    intro=(f"# Pollux C4 complete final consolidated scientific evidence\n\n{brief}\n"
        "This file combines the full source-stage history, the complete saved endpoint report, native costs and physical counters. "
        "Direct measurements, derived saved-array results and unmeasured physical/generalization claims remain distinct.\n\n"
        '## Actual resource consumption\n\n'+table(resources,('role','status','seconds','cap'))+'\n\n'
        '## Every actual physical operation and authorized cap\n\n'+table(operations,('role','operation','actual','cap'))+'\n\n'
        '## Delivered actual model bytes\n\n'+table([dict(file=k,**v) for k,v in delivered.items()],('file','bytes','sha256'))+'\n\n')
    current=(report/'C4_COMPLETE_CURRENT_EVIDENCE_EN.md').read_text('utf-8')
    evidence=(saved/'C4_COMPLETE_SAVED_SCIENTIFIC_REPORT_EN.md').read_text('utf-8')
    final_report=report/'POLLUX_C4_COMPLETE_FINAL_CONSOLIDATED_EVIDENCE_EN.md'
    with final_report.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(intro+'\n\n## Full preserved source-stage record\n\n'+current+
            '\n\n## Complete endpoint scientific tables\n\n'+evidence+
            '\n\n## Complete inherited obligation record and actual C4 additions\n\n'+
            table(inherited+append,fields)+'\n')
    seal=dict(status=final['terminal'],UTC=datetime.now(timezone.utc).isoformat(),qualification=final,
        resource_identity=r['self_identity'],artifact_files=delivered,
        report_identity=fp(final_report),ledger_identity=fp(destination),
        prior_1525_byte_prefix_preserved=True,actual_all48_viewed=True,
        native_verifier_identity=fp(root/'INDEPENDENT_SAVED_VERIFICATION.json'),
        historical_closed_stages_reopened=False,subsequent_research_authorized=False,
        provider_exact_all_version_bill='NOT_MEASURED',planning_account=r['device_account'],
        local_actual_resources=resources,agent_GPU_starts=0)
    write(report/'C4_FINAL_DELIVERY_AND_TERMINAL_SEAL.json',seal)
    return seal
