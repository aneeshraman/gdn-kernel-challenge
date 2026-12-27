run() { echo "##### $*"; date; python -W ignore -u "$@" 2>&1 | grep -v "USDT\|_CudaDevice"; }
case $T in
0) run evaluate_scored.py submission --e2e-only --out /tmp/r.json ;;
1) run evaluate_scored.py submission --kernels-only --out /tmp/r.json ;;
2) run experiments/backbone/agree.py submission ;;
esac
