from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.external_datasets.oulad_anonymised import ImportConfig, import_oulad_anonymised
from src.paper_latency.config import DEFAULT_SEEDS, parse_int_list

def main():
    p=argparse.ArgumentParser(description='Convert OULAD anonymisedData into the raw_grid schema used by this experiment bed.')
    p.add_argument('--zip-path',default='data/external/anonymisedData.zip')
    p.add_argument('--project-root',default='.')
    p.add_argument('--seeds',default=','.join(str(x) for x in DEFAULT_SEEDS[:3]))
    p.add_argument('--enrollment-limit',type=int,default=None)
    p.add_argument('--snapshot-frequency-days',type=int,default=7)
    p.add_argument('--churn-inactivity-days',type=int,default=28)
    p.add_argument('--dormant-inactivity-days',type=int,default=14)
    p.add_argument('--start-date',default='2023-01-01')
    p.add_argument('--no-vle',action='store_true')
    p.add_argument('--vle-chunksize',type=int,default=1_000_000)
    a=p.parse_args()
    cfg=ImportConfig(project_root=Path(a.project_root).resolve(),source_path=Path(a.zip_path).resolve(),seeds=parse_int_list(a.seeds,DEFAULT_SEEDS[:3]),enrollment_limit=a.enrollment_limit,snapshot_frequency_days=a.snapshot_frequency_days,churn_inactivity_days=a.churn_inactivity_days,dormant_inactivity_days=a.dormant_inactivity_days,start_date=a.start_date,use_vle=not a.no_vle,vle_chunksize=a.vle_chunksize)
    print(json.dumps(import_oulad_anonymised(cfg),ensure_ascii=False,indent=2))
if __name__=='__main__': raise SystemExit(main())
