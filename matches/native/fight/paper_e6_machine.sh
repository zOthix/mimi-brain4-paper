#!/bin/bash
# Rule paper-e6 (native/findings/paper_e6.md on branch paper-e6): the machine a job ran on, for the record (ERHEA_PI thinks by the wall clock,
# so its strength depends on the machine). usage: paper_e6_machine.sh OUTFILE   writes type= (AWS instance type, or the host name), cpus=, model=
O="$1"; mkdir -p "$(dirname "$O")"
TOK=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null)
T=$(curl -s -m 2 -H "X-aws-ec2-metadata-token: $TOK" http://169.254.169.254/latest/meta-data/instance-type 2>/dev/null)
L=$(curl -s -m 2 -H "X-aws-ec2-metadata-token: $TOK" http://169.254.169.254/latest/meta-data/instance-life-cycle 2>/dev/null)
case "$T" in *.*) ;; *) T="host-$(hostname -s)"; L=local;; esac
{ echo "type=$T"; echo "lifecycle=$L"; echo "cpus=$(nproc)"; echo "model=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"; echo "date=$(date -u +%FT%TZ)"; echo "commit=${PAPER_COMMIT:-?}"; } > "$O"
sed 's/^/paper_e6_machine: /' "$O"
