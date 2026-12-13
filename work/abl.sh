P=../../.venv/Scripts/python.exe
C="-n=500 -p=learning_rate:0.02 -p=num_leaves:31 -p=min_data_in_leaf:500 -p=lambda_l2:10"
run(){ name=$1; shift; for v in 3 4; do echo "$name v=$v $($P train.py val $C -v=$v "$@" 2>&1 | grep exact)"; done; }
run "$@"
