cd /tmp/col; rm -f sm-*.ready
for i in 0 1; do for k in 1 4; do n=sm-$k-$i; tmux -f /exec-daemon/tmux.portal.conf kill-session -t $n 2>/dev/null; tmux -f /exec-daemon/tmux.portal.conf new-session -d -s $n "/agent/repos/Zima/.venv/bin/python /tmp/col/repl.py /tmp/zima-main $n run $k > /tmp/col/$n.log 2>&1"; done; done
while [ $(ls sm-*.ready 2>/dev/null | wc -l) -lt 4 ]; do sleep 1; done
