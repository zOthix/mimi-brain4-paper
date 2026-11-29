for FM in "" "pos=0,keep=1,slots=65536,k=1.5"; do for N in 1 2 4; do python3 /tmp/rss.py "$FM" $N; done; done
