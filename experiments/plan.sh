run() { echo "##### $*"; date; python -W ignore -u "$@" 2>&1 | grep -v "USDT\|_CudaDevice"; }
case $T in
0) run evaluate_scored.py submission --e2e-only --out /tmp/r.json; run experiments/backbone/agree.py submission ;;
1) run evaluate_scored.py submission --kernels-only --out /tmp/r.json; run evaluate.py submission --kernels-only --out /tmp/public.json ;;
2) run evaluate.py submission --e2e-only --out /tmp/r.json ;;
esac
