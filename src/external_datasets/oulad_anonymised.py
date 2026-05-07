from __future__ import annotations

import os, shutil, zipfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = {'studentInfo.csv','studentRegistration.csv','courses.csv','assessments.csv','studentAssessment.csv','vle.csv','studentVle.csv'}
EVENT_MAP = {'homepage':'visit','forumng':'support_contact','oucontent':'page_view','resource':'page_view','subpage':'page_view','url':'page_view','page':'page_view','externalquiz':'search','quiz':'search','questionnaire':'support_contact','ouwiki':'add_to_cart','dataplus':'add_to_cart','glossary':'add_to_cart','oucollaborate':'support_contact','sharedsubpage':'page_view','folder':'page_view','htmlactivity':'page_view','repeatactivity':'page_view','dualpane':'page_view'}
COST = {'onboarding_nudge':3000,'assessment_reminder':5000,'retention_support':7000}

@dataclass(frozen=True)
class ImportConfig:
    project_root: Path
    source_path: Path
    seeds: tuple[int, ...] = (41,42,43)
    enrollment_limit: int | None = None
    snapshot_frequency_days: int = 7
    churn_inactivity_days: int = 28
    dormant_inactivity_days: int = 14
    start_date: str = '2023-01-01'
    use_vle: bool = True
    vle_chunksize: int = 1_000_000

def _source_dir(src: Path, work: Path) -> Path:
    if src.is_dir(): return src
    out = work/'extracted_anonymisedData'; out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zf:
        names = {Path(n).name for n in zf.namelist()}
        miss = sorted(REQUIRED - names)
        if miss: raise ValueError(f'Missing OULAD tables: {miss}')
        for n in zf.namelist():
            b = Path(n).name
            if b in REQUIRED:
                with zf.open(n) as r, (out/b).open('wb') as w: shutil.copyfileobj(r,w)
    return out

def _ratio(a,b,default=0.0):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float); o=np.full_like(a,default,dtype=float); m=np.isfinite(a)&np.isfinite(b)&(b!=0); o[m]=a[m]/b[m]; o[~np.isfinite(o)]=default; return o

def _imd(x):
    if pd.isna(x): return 50.0
    s=str(x).replace('%','')
    if '-' not in s: return 50.0
    try:
        a,b=s.split('-',1); return (float(a)+float(b))/2
    except Exception: return 50.0

def _rank_map(s, mp, d=0.5): return s.map(mp).fillna(d).astype(float)

def _enroll(sd: Path, start: pd.Timestamp, limit):
    info=pd.read_csv(sd/'studentInfo.csv'); reg=pd.read_csv(sd/'studentRegistration.csv'); courses=pd.read_csv(sd/'courses.csv')
    e=info.merge(reg,on=['code_module','code_presentation','id_student'],how='left').merge(courses,on=['code_module','code_presentation'],how='left')
    e=e.sort_values(['code_module','code_presentation','id_student']).reset_index(drop=True)
    if limit and int(limit)<len(e):
        rng=np.random.default_rng(42); idx=np.sort(rng.choice(e.index, size=int(limit), replace=False)); e=e.loc[idx].reset_index(drop=True)
    e['customer_id']=np.arange(1,len(e)+1)
    e['date_registration']=pd.to_numeric(e['date_registration'],errors='coerce').fillna(0).clip(lower=-30).astype(int)
    e['date_unregistration']=pd.to_numeric(e['date_unregistration'],errors='coerce')
    e['module_presentation_length']=pd.to_numeric(e['module_presentation_length'],errors='coerce').fillna(270).astype(int)
    e['signup_date']=start+pd.to_timedelta(e['date_registration'],unit='D')
    e['course_end_date']=start+pd.to_timedelta(e['module_presentation_length'],unit='D')
    e['unregistration_date']=pd.NaT
    m=e['date_unregistration'].notna(); e.loc[m,'unregistration_date']=start+pd.to_timedelta(e.loc[m,'date_unregistration'].astype(int),unit='D')
    return e

def _cmap(e): return e[['code_module','code_presentation','id_student','customer_id']]

def _orders(sd,e,start):
    a=pd.read_csv(sd/'assessments.csv').rename(columns={'date':'assessment_due_day'})
    s=pd.read_csv(sd/'studentAssessment.csv',na_values=['?']); s['score']=pd.to_numeric(s['score'],errors='coerce'); s['date_submitted']=pd.to_numeric(s['date_submitted'],errors='coerce')
    x=s.merge(a,on='id_assessment',how='left').merge(_cmap(e),on=['code_module','code_presentation','id_student'],how='inner')
    x=x[x['date_submitted'].notna()].copy(); x['date_submitted']=x['date_submitted'].astype(int)
    x['assessment_due_day']=pd.to_numeric(x['assessment_due_day'],errors='coerce').fillna(x['date_submitted']).astype(int)
    x['weight']=pd.to_numeric(x['weight'],errors='coerce').fillna(0.0); x['score']=x['score'].fillna(x['score'].median()).clip(0,100)
    late=(x['date_submitted']-x['assessment_due_day']).clip(lower=0)
    x['net_amount']=(x['score']*np.maximum(x['weight'],1.0)*100).round(2); x['discount_amount']=(late*np.maximum(x['weight'],1.0)*20).round(2); x['gross_amount']=x['net_amount']+x['discount_amount']
    x['coupon_used']=((pd.to_numeric(x.get('is_banked',0),errors='coerce').fillna(0).astype(int)==1)|(late>0)).astype(int); x['quantity']=1
    x['order_time']=start+pd.to_timedelta(x['date_submitted'],unit='D')+pd.to_timedelta((x['id_assessment']%10)+9,unit='h')
    x['order_id']='assess_'+x['customer_id'].astype(str)+'_'+x['id_assessment'].astype(str)+'_'+x.groupby(['customer_id','id_assessment']).cumcount().astype(str)
    x['item_category']=x['code_module'].astype(str)+'_'+x['assessment_type'].astype(str)
    return x[['order_id','customer_id','order_time','item_category','quantity','gross_amount','discount_amount','net_amount','coupon_used']].sort_values(['customer_id','order_time']), x[['customer_id','id_assessment','assessment_type','assessment_due_day','date_submitted','score','weight','code_module','code_presentation']]

def _vle(sd,e,chunksize,use_vle):
    cols=['customer_id','date','event_type','sum_click']
    if not use_vle: return pd.DataFrame(columns=cols)
    site=pd.read_csv(sd/'vle.csv',usecols=['id_site','activity_type']); site['activity_type']=site['activity_type'].fillna('page').astype(str).str.lower(); site=site.drop_duplicates('id_site')
    cm=_cmap(e); parts=[]; usecols=['code_module','code_presentation','id_student','id_site','date','sum_click']
    for c in pd.read_csv(sd/'studentVle.csv',usecols=usecols,chunksize=chunksize):
        c['date']=pd.to_numeric(c['date'],errors='coerce'); c=c[c['date'].notna()].copy(); c['date']=c['date'].astype(int).clip(-14,320)
        c['sum_click']=pd.to_numeric(c['sum_click'],errors='coerce').fillna(0).clip(lower=0); c=c.merge(cm,on=['code_module','code_presentation','id_student'],how='inner')
        if c.empty: continue
        c=c.merge(site,on='id_site',how='left'); c['event_type']=c['activity_type'].map(EVENT_MAP).fillna('page_view')
        parts.append(c.groupby(['customer_id','date','event_type'],as_index=False)['sum_click'].sum())
    return pd.concat(parts,ignore_index=True).groupby(['customer_id','date','event_type'],as_index=False)['sum_click'].sum() if parts else pd.DataFrame(columns=cols)

def _customers(e,orders,vle):
    b=e.copy(); o=orders.groupby('customer_id').agg(submitted_assessments=('order_id','count'),monetary=('net_amount','sum'),late_or_banked_ratio=('coupon_used','mean')).reset_index()
    clk=vle.groupby('customer_id').agg(total_clicks=('sum_click','sum'),active_vle_days=('date','nunique')).reset_index() if len(vle) else pd.DataFrame(columns=['customer_id','total_clicks','active_vle_days'])
    b=b.merge(o,on='customer_id',how='left').merge(clk,on='customer_id',how='left').fillna({'submitted_assessments':0,'monetary':0,'late_or_banked_ratio':0,'total_clicks':0,'active_vle_days':0})
    dis=((100-b['imd_band'].map(_imd))/100).clip(0,1); edu=_rank_map(b['highest_education'],{'No Formal quals':.2,'Lower Than A Level':.35,'A Level or Equivalent':.55,'HE Qualification':.75,'Post Graduate Qualification':.95}); age=_rank_map(b['age_band'],{'0-35':.35,'35-55':.65,'55<=':.9}); att=pd.to_numeric(b['num_of_prev_attempts'],errors='coerce').fillna(0).clip(0,5); cred=pd.to_numeric(b['studied_credits'],errors='coerce').fillna(60).clip(30,600)
    click=b['total_clicks'].rank(pct=True).fillna(0); ar=b['submitted_assessments'].rank(pct=True).fillna(0); workload=((cred-cred.min())/max(float(cred.max()-cred.min()),1)).clip(0,1)
    coupon=(.4*click+.25*ar+.2*dis+.15*(1-edu)).clip(0,1); price=(.55*dis+.25*workload+.2*(att/5)).clip(0,1); fatigue=(.45*workload+.35*(att/5)+.2*coupon).clip(0,1); dep=(.5*dis+.3*b['late_or_banked_ratio']+.2*(1-edu)).clip(0,1); brand=(.45*edu+.3*age+.25*(1-dis)).clip(0,1)
    persona=np.select([(edu>=.75)&(att==0)&(workload<=.35),(click>=.7)&(ar>=.6),dis>=.65,att>=2,workload>=.7],['vip_loyal','regular_loyal','price_sensitive','churn_progressing','explorer'],default='regular_loyal')
    lift=(.14*coupon+.08*dis-.08*fatigue-.05*brand).clip(-.15,.35); seg=np.select([lift>=.10,(lift>=.02)&(lift<.10),lift>-.03],['persuadable','sure_thing','lost_cause'],default='sleeping_dog')
    cust=pd.DataFrame({'customer_id':b['customer_id'].astype(int),'persona':persona,'uplift_segment_true':seg,'signup_date':pd.to_datetime(b['signup_date']).dt.floor('D'),'acquisition_month':b['code_presentation'].astype(str),'region':b['region'].fillna('unknown').astype(str),'device_type':'online_learning_platform','acquisition_channel':b['code_module'].astype(str),'coupon_affinity':coupon.round(6),'price_sensitivity':price.round(6),'discount_fatigue_sensitivity':fatigue.round(6),'offer_dependency_risk':dep.round(6),'brand_sensitivity':brand.round(6)})
    return cust, pd.DataFrame({'customer_id':b['customer_id'].astype(int),'treatment_lift_base':lift.round(6)})

def _campaign(e,assess,start):
    b=e[['customer_id','signup_date','date_unregistration','studied_credits','num_of_prev_attempts']].copy(); needs=(pd.to_numeric(b['num_of_prev_attempts'],errors='coerce').fillna(0)>0)|(pd.to_numeric(b['studied_credits'],errors='coerce').fillna(60)>90)
    b['contacted']=((b['customer_id']*1103515245+12345)%100 < np.where(needs,72,58)).astype(int); c=b[b['contacted'].eq(1)].copy(); rows=[]
    for cid,sd in c[['customer_id','signup_date']].itertuples(index=False): rows.append({'exposure_id':f'oulad_onboard_{cid}','customer_id':int(cid),'exposure_time':pd.Timestamp(sd)+pd.Timedelta(days=2,hours=9),'campaign_type':'onboarding_nudge','coupon_cost':COST['onboarding_nudge']})
    rem=assess.merge(c[['customer_id']],on='customer_id',how='inner').sort_values(['customer_id','assessment_due_day']).groupby('customer_id').head(5)
    for r in rem.itertuples(index=False): rows.append({'exposure_id':f'oulad_reminder_{int(r.customer_id)}_{int(r.id_assessment)}','customer_id':int(r.customer_id),'exposure_time':start+pd.Timedelta(days=max(int(r.assessment_due_day)-7,-5),hours=10),'campaign_type':'assessment_reminder','coupon_cost':COST['assessment_reminder']})
    sup=c[c['date_unregistration'].notna()]
    for r in sup.itertuples(index=False): rows.append({'exposure_id':f'oulad_support_{int(r.customer_id)}','customer_id':int(r.customer_id),'exposure_time':start+pd.Timedelta(days=max(int(r.date_unregistration)-7,-1),hours=11),'campaign_type':'retention_support','coupon_cost':COST['retention_support']})
    exp=pd.DataFrame(rows,columns=['exposure_id','customer_id','exposure_time','campaign_type','coupon_cost']); exp['exposure_time']=pd.to_datetime(exp['exposure_time'])
    first=exp.sort_values(['customer_id','exposure_time']).groupby('customer_id',as_index=False).agg(assigned_at=('exposure_time','first'),campaign_type=('campaign_type','first'),coupon_cost=('coupon_cost','mean'),exposure_count=('exposure_id','size')) if len(exp) else pd.DataFrame(columns=['customer_id','assigned_at','campaign_type','coupon_cost','exposure_count'])
    first['treatment_flag']=1; first['treatment_group']='contacted'; first['redeemed_campaigns']=0; first['coupon_redeem_count_total']=0
    return exp, first

def _treatment(cust,contact,lift):
    o=cust[['customer_id','signup_date']].merge(contact,on='customer_id',how='left').merge(lift,on='customer_id',how='left')
    o['assigned_at']=pd.to_datetime(o['assigned_at']).fillna(pd.to_datetime(o['signup_date'])); o['campaign_type']=o['campaign_type'].fillna('none'); o['coupon_cost']=pd.to_numeric(o['coupon_cost'],errors='coerce').fillna(0).round().astype(int); o['treatment_flag']=pd.to_numeric(o['treatment_flag'],errors='coerce').fillna(0).astype(int); o['treatment_group']=np.where(o['treatment_flag'].eq(1),'contacted','control'); o['exposure_count']=pd.to_numeric(o.get('exposure_count',0),errors='coerce').fillna(0).astype(int); o['redeemed_campaigns']=0; o['coupon_redeem_count_total']=0
    return o[['customer_id','treatment_group','treatment_flag','campaign_type','coupon_cost','assigned_at','exposure_count','redeemed_campaigns','coupon_redeem_count_total','treatment_lift_base']]

def _events(orders,exp,vle,start):
    blocks=[]
    if len(vle):
        v=vle.copy(); v['timestamp']=start+pd.to_timedelta(v['date'].astype(int),unit='D')+pd.to_timedelta(v['event_type'].map({'visit':8,'page_view':9,'search':10,'add_to_cart':11,'support_contact':12}).fillna(9).astype(int),unit='h'); v['session_id']='vle_'+v['customer_id'].astype(str)+'_'+v['date'].astype(str); v['item_category']='vle_clicks'; blocks.append(v[['customer_id','timestamp','event_type','session_id','item_category']])
    for et,m in [('visit',-25),('page_view',-18),('search',-12),('purchase',0)]:
        d=orders[['customer_id','order_id','item_category']].copy(); d['timestamp']=pd.to_datetime(orders['order_time'])+pd.to_timedelta(m,unit='m'); d['event_type']=et; d['session_id']='assess_'+d['order_id'].astype(str); blocks.append(d[['customer_id','timestamp','event_type','session_id','item_category']])
    if len(exp):
        x=exp[['customer_id','exposure_id','exposure_time','campaign_type']].copy(); x['timestamp']=pd.to_datetime(x['exposure_time'])+pd.Timedelta(hours=4); x['event_type']='coupon_open'; x['session_id']='campaign_'+x['exposure_id'].astype(str); x['item_category']=x['campaign_type']; blocks.append(x[['customer_id','timestamp','event_type','session_id','item_category']])
    ev=pd.concat(blocks,ignore_index=True).dropna(subset=['customer_id','timestamp']).sort_values(['customer_id','timestamp','event_type']).reset_index(drop=True); ev['customer_id']=ev['customer_id'].astype(int); ev['event_id']='evt_'+(np.arange(len(ev))+1).astype(str); return ev[['event_id','customer_id','timestamp','event_type','session_id','item_category']]

def _snap(e,cust,events,orders,exp,freq,dorm,churn):
    start=pd.to_datetime(cust['signup_date']).min().floor('D'); end=pd.to_datetime(e['course_end_date']).max().floor('D'); dates=pd.date_range(start,end,freq=f'{freq}D')
    ed=events.assign(date=pd.to_datetime(events['timestamp']).dt.floor('D')).groupby('customer_id')['date'].apply(list).to_dict(); vd=events[events['event_type'].eq('visit')].assign(date=lambda x:pd.to_datetime(x['timestamp']).dt.floor('D')).groupby('customer_id')['date'].apply(list).to_dict(); pdays=orders.assign(date=pd.to_datetime(orders['order_time']).dt.floor('D')).groupby('customer_id')['date'].apply(list).to_dict(); amts=orders.assign(date=pd.to_datetime(orders['order_time']).dt.floor('D')).groupby('customer_id').apply(lambda d:list(zip(d['date'],pd.to_numeric(d['net_amount']).fillna(0)))).to_dict(); xd=exp.assign(date=pd.to_datetime(exp['exposure_time']).dt.floor('D')).groupby('customer_id')['date'].apply(list).to_dict() if len(exp) else {}; unreg=e.set_index('customer_id')['unregistration_date'].to_dict(); rows=[]
    for cid,signup in cust[['customer_id','signup_date']].itertuples(index=False):
        cid=int(cid); signup=pd.Timestamp(signup).floor('D'); visits=sorted(vd.get(cid,[])); evs=sorted(ed.get(cid,[])); purs=sorted(pdays.get(cid,[])); sp=sorted(amts.get(cid,[])); xs=sorted(xd.get(cid,[])); drop=pd.Timestamp(unreg.get(cid)) if pd.notna(unreg.get(cid)) else pd.NaT
        for dt in dates:
            if dt<signup: continue
            vh=[d for d in visits if d<=dt]; eh=[d for d in evs if d<=dt]; ph=[d for d in purs if d<=dt]; xh=[d for d in xs if d<=dt]; ah=[a for d,a in sp if d<=dt]
            lastv=vh[-1] if vh else pd.NaT; lastp=ph[-1] if ph else pd.NaT; anchors=[d for d in [lastp, eh[-1] if eh else pd.NaT] if pd.notna(d)]; anchor=max(anchors) if anchors else signup; inact=int((dt-anchor).days)
            status='active'
            if pd.notna(drop) and dt>=drop: status='churn_risk'; inact=max(inact,int((dt-drop).days))
            elif inact>=churn: status='churn_risk'
            elif inact>=dorm: status='dormant'
            rows.append({'customer_id':cid,'snapshot_date':dt,'last_visit_date':lastv,'last_purchase_date':lastp,'visits_total':len(vh),'purchases_total':len(ph),'monetary_total':round(float(np.sum(ah)) if ah else 0,2),'inactivity_days':inact,'current_status':status,'recent_visit_score':round(min(sum((dt-d).days<=28 for d in vh)/10,1),6),'recent_purchase_score':round(min(sum((dt-d).days<=28 for d in ph)/3,1),6),'recent_exposure_score':round(min(sum((dt-d).days<=28 for d in xh)/3,1),6)})
    return pd.DataFrame(rows)

def _summary(cust,orders,exp,snap):
    latest=snap.sort_values(['customer_id','snapshot_date']).groupby('customer_id').tail(1); o=orders.groupby('customer_id').agg(total_orders=('order_id','count'),total_net_sales=('net_amount','sum'),avg_order_value=('net_amount','mean'),coupon_order_ratio=('coupon_used','mean')).reset_index(); x=exp.groupby('customer_id').agg(total_exposures=('exposure_id','count'),avg_coupon_cost=('coupon_cost','mean')).reset_index() if len(exp) else pd.DataFrame(columns=['customer_id','total_exposures','avg_coupon_cost'])
    return cust.merge(o,on='customer_id',how='left').merge(x,on='customer_id',how='left').merge(latest[['customer_id','snapshot_date','current_status','inactivity_days','recent_visit_score','recent_purchase_score','recent_exposure_score']],on='customer_id',how='left').fillna({'total_orders':0,'total_net_sales':0,'avg_order_value':0,'coupon_order_ratio':0,'total_exposures':0,'avg_coupon_cost':0})

def _cohort(cust,orders):
    c=cust[['customer_id','signup_date','acquisition_month']].copy(); c['cohort_month']=c['acquisition_month'].astype(str); m=c.merge(orders[['customer_id','order_time']],on='customer_id',how='left'); m['cohort_period']=((pd.to_datetime(m['order_time'])-pd.to_datetime(m['signup_date'])).dt.days//30).astype(float); v=m[m['cohort_period'].notna() & (m['cohort_period']>=0)].copy(); v['cohort_period']=v['cohort_period'].astype(int); r=v.groupby(['cohort_month','cohort_period'])['customer_id'].nunique().rename('retained_customers').reset_index(); size=c.groupby('cohort_month')['customer_id'].nunique().rename('cohort_size').reset_index(); out=r.merge(size,on='cohort_month',how='left'); out['retention_rate']=_ratio(out['retained_customers'],out['cohort_size']); return out.sort_values(['cohort_month','cohort_period'])

def _export(seed_dir,tables):
    seed_dir.mkdir(parents=True,exist_ok=True)
    for n,d in tables.items(): d.to_csv(seed_dir/f'{n}.csv',index=False)

def _copytree(src,dst):
    try: shutil.copytree(src,dst,copy_function=os.link)
    except Exception: shutil.copytree(src,dst)

def import_oulad_anonymised(config: ImportConfig) -> dict[str,object]:
    work=config.project_root/'artifacts'/'external_imports'/'oulad_anonymised'; work.mkdir(parents=True,exist_ok=True); sd=_source_dir(config.source_path,work); start=pd.Timestamp(config.start_date)
    e=_enroll(sd,start,config.enrollment_limit); orders,assess=_orders(sd,e,start); vle=_vle(sd,e,config.vle_chunksize,config.use_vle); cust,lift=_customers(e,orders,vle); exp,contact=_campaign(e,assess,start); treat=_treatment(cust,contact,lift); ev=_events(orders,exp,vle,start); snap=_snap(e,cust,ev,orders,exp,config.snapshot_frequency_days,config.dormant_inactivity_days,config.churn_inactivity_days); summ=_summary(cust,orders,exp,snap); cohort=_cohort(cust,orders)
    tables={'customers':cust.sort_values('customer_id'),'events':ev,'orders':orders,'state_snapshots':snap,'campaign_exposures':exp,'treatment_assignments':treat.sort_values('customer_id'),'customer_summary':summ.sort_values('customer_id'),'cohort_retention':cohort}
    raw=config.project_root/'artifacts'/'raw_grid'; p=raw/f'seed_{int(config.seeds[0])}';
    if p.exists(): shutil.rmtree(p)
    _export(p,tables)
    for s in config.seeds[1:]:
        d=raw/f'seed_{int(s)}';
        if d.exists(): shutil.rmtree(d)
        _copytree(p,d)
    counts=cust.merge(e[['customer_id','final_result']],on='customer_id',how='left')['final_result'].value_counts(dropna=False).to_dict()
    man={'dataset':'OULAD anonymisedData','schema_note':'OULAD enrollments->customer_id; assessments->orders; VLE clicks->events; educational nudges->campaign_exposures.','source_path':str(config.source_path),'source_dir':str(sd),'seeds':[int(s) for s in config.seeds],'enrollment_count':int(cust['customer_id'].nunique()),'order_count':int(len(orders)),'event_count':int(len(ev)),'snapshot_count':int(len(snap)),'exposure_count':int(len(exp)),'date_min':str(pd.to_datetime(ev['timestamp']).min().date()) if len(ev) else None,'date_max':str(pd.to_datetime(ev['timestamp']).max().date()) if len(ev) else None,'final_result_counts':{str(k):int(v) for k,v in counts.items()},'primary_seed_dir':str(p),'use_vle':bool(config.use_vle)}
    pd.Series(man,dtype='object').to_json(work/'import_manifest.json',force_ascii=False,indent=2); return man
