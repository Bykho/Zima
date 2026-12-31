n=$1; rm -f /tmp/col/$n.out; cp $2 /tmp/col/$n.c0; mv /tmp/col/$n.c0 /tmp/col/$n.cmd; while [ ! -f /tmp/col/$n.out ]; do sleep .1; done; cat /tmp/col/$n.out
