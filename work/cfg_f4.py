F4=True
CNT=['it_cnt_day','it_nq_day','q_nsearch_day','it_q_share','it_ndays']
CFGS=[dict(name='f4_all'),
      dict(name='f4_nocnt',drop=CNT),
      dict(name='qsm_f4',loss='QuerySoftMax',it=1000,lr=0.03)]
