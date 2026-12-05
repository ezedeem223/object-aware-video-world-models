"""Byte/documentary C3 delivery after actual saved verification and viewing.

No tensors, source arrays, model runtime or provider API. Never mark unviewed
images complete. The prior1512 rows are an exact byte prefix, not rewritten.
"""
from datetime import datetime,timezone
from pathlib import Path
import argparse
import csv
import io
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pollux.quality_recovery.c3.contract import authority,absolute,read,write,fp
from pollux.quality_recovery.c3.handoff import table


def close(packet,grant):
    r,g=authority(packet,grant,numerical=False)
    root=absolute(r['output_root']);report=absolute(r['report_root']);report.mkdir(parents=True,exist_ok=True)
    accepted=read(absolute(r['local_base'])/'TAIL_NATIVE_ACCEPTANCE_POINTER.json')
    if fp(absolute(accepted['path']))!=accepted['identity']:raise PermissionError('Actual exact native tail acceptance')
    saved=root/'saved_handoff';v=read(root/'INDEPENDENT_SAVED_VERIFICATION.json')
    if v['status']!='C3_INDEPENDENT_FULL_SAVED_OUTPUT_VERIFICATION_PASS':raise PermissionError('Actual full independent verification')
    verifier=read(root/'workers/saved_verify_rank0/WORKER_RESULT.json')
    if verifier['status']!='PASS':raise PermissionError('Complete bounded verifier including figures and report')
    expected=read(saved/'VISUAL_REVIEW_REQUIRED.json')['required_images']
    viewed=read(absolute(r['visual_review_path']))
    records=viewed.get('images',[])
    if (viewed['status']!='ACTUAL_ALL_FIXED_IMAGES_VIEWED' or not viewed.get('reviewer') or
            len(records)!=48 or {x['path'] for x in records}!={x['path'] for x in expected}):
        raise PermissionError('Actual39 contrasts plus nine timelines must have recorded viewing')
    byname={x['path']:x for x in records}
    for item in expected:
        actual=byname[item['path']]
        if actual['identity']!=item['identity'] or fp(root/item['path'])!=item['identity'] or not actual.get('observation'):
            raise PermissionError('Exact images and substantive actual observations')
    decision=read(root/'C3_scored/C3_DECISION.json')
    tier=decision['tier']
    if tier in ('TECHNICAL_STOP','UNDERPOWERED_UNRESOLVED'):terminal='C3_INCOMPLETE'
    else:terminal='C3_COMPLETE_BOTH_PASS' if tier=='BOTH_PASS' else 'C3_COMPLETE_PARTIAL_OR_NO_UPGRADE'
    target=absolute(r['artifact_root']);target.mkdir(exist_ok=False)
    deliver={}
    for name in ('C3_INITIAL.pt','C3_INITIAL_WEIGHTS_ONLY.pt','C3_MIDPOINT.pt','C3_MIDPOINT_WEIGHTS_ONLY.pt',
            'C3_FINAL.pt','C3_FINAL_WEIGHTS_ONLY.pt'):
        original=root/name;receipt=read(root/(name.replace('.pt','.receipt.json')))
        if fp(original)!=receipt['identity']:raise ValueError('Exact native model delivery bytes')
        shutil.copyfile(original,target/name);shutil.copyfile(root/(name.replace('.pt','.receipt.json')),target/(name.replace('.pt','.receipt.json')))
        if fp(target/name)!=receipt['identity']:raise ValueError('Copied actual model identity')
        deliver[name]=receipt['identity']
    write(target/'FROZEN_R4_EXACT_REFERENCE.json',dict(weights_path=r['codec_weights_path'],
        weights_identity=r['input_identities'][r['codec_weights_path']],cache_path=r['cache_path'],
        cache_identity=r['input_identities'][r['cache_path']],manifest_path=r['cache_manifest_path'],
        manifest_identity=r['input_identities'][r['cache_manifest_path']],full_state_sha=r['codec_state_sha'],
        copied_or_reencoded=False))
    for name in ('MODEL_CARD_AND_RESEARCH_BRIEF_EN.md','SCIENTIFIC_RESEARCH_BRIEF_EN.md','PRIVATE_PRESENTATION_LANGUAGE_DRAFT_EN.md',
            'PRIVATE_REPLAY.html','ARCHITECTURE_AND_ACCESS.md'):
        shutil.copyfile(saved/name,report/name)
    # Replay remains alongside its relative image asset; no copy of float arrays.
    shutil.copytree(saved/'visuals',report/'visuals')
    ancestor=absolute(r['inherited_ledger_path']);ancestor_bytes=ancestor.read_bytes()
    prior=list(csv.DictReader(io.StringIO(ancestor_bytes.decode('utf-8-sig'))))
    if len(prior)!=1512 or sum(x['family']=='ORIGINAL274' for x in prior)!=274:
        raise ValueError('All original274 and entire inherited1512 rows')
    fields=list(prior[0]);append=[]
    clauses=(('A1','Question/baseline preserved','C0 baseline and fixed R4-to-C3 question'),
        ('A2','AUTHORIZED_PRIVATE_RESEARCH_ONLY','Exact owner packet, resources, provider uncertainty and rights'),
        ('A3','ACTUAL_NEURAL_PATH_VERIFIED','Full architecture, attention/cache and clock fixtures'),
        ('A4_A5','R4_ADOPTED_HISTORICAL_STATUSES_PRESERVED','R02 native GO and untouched earlier negatives'),
        ('A6','ACTUAL_FROZEN_SCHEDULE_AND_OBJECTIVE','32768 ordered draws; original target-owned λ1 weights'),
        ('A7','COMPLETE8192_WITH_SCHEDULED_RESTORE','Initial/mid/final checkpoint, exact replicas/optimizer/RNG'),
        ('A8',tier,'Original predictive and action conjunctions; full55/31/8 evidence'),
        ('A9','MEASURED_SAME_PATH_NO_C0_SPEEDUP_CLAIM','Actual registered synchronized step and complete-H32 timing'),
        ('A10','ACTUAL_SCRIPTED_LIVE_STEP_RESET_NOT_HUMAN_PLAY','One precommitted32-step actual production API; saved replay labelled'),
        ('A11',terminal,'Full verified local model and evidence delivery; finite stop'),
        ('A12','INHERITED_LIMITATIONS_PRESERVED','No held-out generalization, physical qualification or release rights'),
        ('M1','PRIOR_R02_INQUIRY_CLOSED_UNKNOWN_RETAINED','Opaque v2 cost/ops remain NOT_MEASURED'),
        ('M2_M8','ACTUAL_EVIDENCE_AND_BOUNDED_INTERPRETATION','Fixed freeze, numerical tests, clock, motion descriptions, capacity and honest demo'))
    for identifier,status,evidence in clauses:
        row=dict.fromkeys(fields,'')
        row.update(id='C3_'+identifier,family='C3_ADDITIVE_TERMINAL',source_path=r['outline_path'],
            source_sha=r['outline_sha256'],line='MULTI',original_text=evidence,original_status='PROSPECTIVE_C3_UNGRANTED',
            current_disposition=status,evidence=r['output_root']+';'+r['artifact_root'],owner_phase='One C3',
            dependency='All inherited1512 rows exact; no scientific or rights waiver',current_execution=terminal)
        append.append(row)
    destination=report/'OBLIGATIONS_LEDGER_THROUGH_C3_FINAL.csv'
    with destination.open('xb') as stream:stream.write(ancestor_bytes)
    with destination.open('a',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writerows(append)
    if destination.read_bytes()[:len(ancestor_bytes)]!=ancestor_bytes:raise ValueError('Untouched inherited ledger byte prefix')
    execution=[]
    for p in sorted(absolute(r['local_base']).glob('local_roles/*/TERMINAL.json')):
        row=read(p);execution.append(dict(path=p.relative_to(ROOT).as_posix(),phase=row.get('phase',row.get('role')),
            status=row['status'],seconds=row['whole_seconds'],cap=row['cap']))
    for phase in ('head','tail'):
        pointer_path=absolute(r['tail_download_pointer_path']) if phase=='tail' and r.get('tail_download_pointer_path') else absolute(r['local_base'])/(phase.upper()+'_DOWNLOAD_POINTER.json')
        pointer=read(pointer_path)
        exported=read(absolute(pointer['exported']))
        execution.append(dict(path=pointer['exported'],phase=phase,status=exported['status'],
            seconds=exported['whole_worker_seconds'],cap=exported['cap']))
    if r.get('prior_failed_tail_export_path'):
        p=absolute(r['prior_failed_tail_export_path']);failed=read(p)
        execution.append(dict(path=r['prior_failed_tail_export_path'],phase='prior_tail_technical_stop',status=failed['status'],seconds=failed['whole_worker_seconds'],cap=failed['cap']))
    operations=[];peaks=[]
    for counter in sorted((root/'workers').glob('*/COUNTERS.json')):
        value=read(counter)
        operations.extend(dict(role=counter.parent.name,operation=k,actual=n,cap=value['caps'][k]) for k,n in value['counts'].items())
        peaks.append(dict(role=counter.parent.name,**value['peak']))
    inputs=[dict(file=k,**val) for k,val in r['input_identities'].items()]
    readme=ROOT/'README.md';prior_readme=readme.read_bytes()
    if r['local_README_appends']!=1:raise PermissionError('One exact private working README update')
    addition=(f'\n\n## Private C3 bounded result — 30 November 2026\n\n'
        f'The fixed fresh C3 trajectory completed 8,192 global updates using the adopted frozen R4 codec. '
        f'Native A8 tier: **{tier}**; predictive: **{decision["prediction_pass"]}**; action: **{decision["action_pass"]}**. '
        f'Presentation default: **{decision["default_presentation_model"]}**. '
        'All results concern exposed TRAIN only. Independent saved-output verification, all39 contrast panels and nine timelines, '
        'the actual scripted step/reset smoke and private model delivery are recorded in '
        '[the complete C3 report](reports/quality_recovery/c3_20261130/POLLUX_C3_COMPLETE_FINAL_CONSOLIDATED_SCIENTIFIC_EVIDENCE_EN.md). '
        'No held-out, physical-fidelity, human-play, real-time or public-release claim.\n')
    with readme.open('ab') as stream:stream.write(addition.encode('utf-8'))
    if readme.read_bytes()[:len(prior_readme)]!=prior_readme:raise ValueError('All existing user README edits preserved byte-for-byte')
    observations='\n\n'.join('**'+x['path']+'**: '+x['observation'] for x in records)
    scope=("No additional training, inference, source collection, ROM, GPU activation, DEV/FINAL access or publication "
        "was performed for documentary delivery. Provider notebook allocations are distinct from native worker clocks. "
        f"The exact active planning account is {r['whole_route_account']['planning_device_seconds']} allocated-device-seconds against {r['whole_route_account']['planning_ceiling']}; "
        "all parent opaque reservations remain without refunds, and headroom is not new authority. Exact per-version billing remains NOT_MEASURED where not exposed. "
        "The earlier opaque R02 record is retained without another inquiry. A negative/partial A8 result remains a complete "
        "finite experiment when execution and delivery are complete. R4 remains adopted in every scientific outcome.")
    report_text=(f'# Pollux C3 — complete final consolidated scientific evidence and actual model delivery\n\n'
        f"Prepared {datetime.now(timezone.utc).isoformat()}. Terminal disposition: **{terminal}**. "
        f"Native A8 tier: **{tier}**. Presentation default: **{decision['default_presentation_model']}**.\n\n"+
        scope+'\n\n## Actual complete execution account\n\n'+table(execution,('phase','status','seconds','cap','path'))+
        '\n\nLocal wall values include their supervised operations; GPU worker values include admission/export. '+
        'The final documentary guardian writes its own terminal after this file, so that last cost is reported in the terminal seal, '+
        'not fabricated as a number here. Read-only status observations are not GPU activation evidence.\n\n'+
        '## Actual attempted/successful counters and exact operation ceilings\n\n'+table(operations,('role','operation','actual','cap'))+
        '\n\n## Measured worker memory peaks\n\n'+table(peaks,('role','host_RSS','GPU_reserved','GPU_allocated'))+
        '\n\n## Exact approved input graph\n\n'+table(inputs,('file','bytes','sha256'))+
        '\n\n## Authority and frozen implementation identities\n\n'+table([
            dict(item='Resource packet',**r['self_identity']),dict(item='Governing C3 outline',**r['input_identities'][r['outline_path']]),
            dict(item='Code binding',**r['code_binding_identity']),dict(item='Private code archive',**r['code_archive_identity'])],('item','bytes','sha256'))+
        '## Actual visual observations: all fixed images\n\n'+observations+'\n\n'+
        '## Model identities\n\n'+table([dict(file=k,**val) for k,val in deliver.items()],('file','bytes','sha256'))+
        '\n\n## Complete inherited obligations\n\n'+table(prior+append,
        ('id','family','original_status','current_disposition','evidence','dependency'))+
        '\n\n## Complete verified scientific report, preserved below without omission\n\n'+
        (saved/'C3_COMPLETE_SAVED_SCIENTIFIC_REPORT_EN.md').read_text('utf-8')+
        ''.join('\n\n## Preserved earlier complete evidence report\n\n'+absolute(item['path']).read_text('utf-8') for item in r.get('consolidated_historical_reports',[]))+
        '\n\n## Final documentary resolution\n\nThe actual48-image review and verified byte delivery above '+
        'resolve the initial saved report\'s documentary-pending statements. They do not alter its values, '+
        'native decision, historical artifacts or scientific limitations. This closes one bounded candidate; '+
        'no further experiment or public change is authorized.\n')
    final=report/'POLLUX_C3_COMPLETE_FINAL_CONSOLIDATED_SCIENTIFIC_EVIDENCE_EN.md'
    with final.open('x',encoding='utf-8',newline='\n') as stream:stream.write(report_text)
    terminal_record=dict(status=terminal,native_A8_tier=tier,predictive=decision['prediction_pass'],action=decision['action_pass'],
        retained_updates=8192,draws=32768,scheduled_restore=4096,independent_saved_verification=v['status'],
        actual_fixed_images_viewed=48,live_demo='ACTUAL_SCRIPTED_STEP_RESET_NOT_HUMAN_PLAY',
        default_presentation_model=decision['default_presentation_model'],private_only=True,
        public_rights='INHERITED_UNRESOLVED_NO_PUBLICATION',independent_generalization='NOT_MEASURED',
        report_identity=fp(final),ledger_identity=fp(destination),native_delivered_files=deliver,
        inherited_prefix_bytes=len(ancestor_bytes),inherited_rows=1512,original274_preserved=True,new_model_calls=0,
        README_prefix_bytes_preserved=len(prior_readme),README_current_identity=fp(readme),
        automatic_next_experiment=False,resource_identity=r['self_identity'])
    write(report/'C3_FINAL_DELIVERY_AND_TERMINAL_SEAL.json',terminal_record)
    return terminal_record


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',required=True);p.add_argument('--grant',required=True)
    a=p.parse_args();print(json.dumps(close(a.packet,a.grant)))
