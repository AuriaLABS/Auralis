#!/usr/bin/env bash
# Dos nodos DiLoCo por TCP cifrado en localhost: las dos réplicas tienen que
# acabar con la misma huella de parámetros y la pérdida tiene que bajar.
set -euo pipefail
BIN=${BIN:-$PWD/target/release/auralis}
T=$(mktemp -d)
cd "$T"
"$BIN" net keygen a.key >/dev/null
"$BIN" net keygen b.key >/dev/null
PA=$("$BIN" net pubkey a.key | tail -1)
PB=$("$BIN" net pubkey b.key | tail -1)
echo "1 $PB" > auth
PORT=${PORT:-7391}
ARGS=(--world 2 --steps 40 --inner 10)
"$BIN" diloco coordinator --listen 127.0.0.1:$PORT --key a.key --authorized auth --save c.bin "${ARGS[@]}" > r0.log 2>&1 &
COORD=$!
sleep 1
"$BIN" diloco join --connect 127.0.0.1:$PORT --rank 1 --key b.key --coordinator "$PA" "${ARGS[@]}" > r1.log 2>&1
wait $COORD
cat r0.log r1.log
f0=$(grep -o 'done rounds=4 params_fingerprint=[0-9a-f]*' r0.log)
f1=$(grep -o 'done rounds=4 params_fingerprint=[0-9a-f]*' r1.log)
[ -n "$f0" ] && [ "$f0" = "$f1" ] || { echo "las réplicas no coinciden: $f0 / $f1"; exit 1; }
first=$(grep -o 'round=0 .*loss=[0-9.]*' r0.log | grep -o 'loss=[0-9.]*' | cut -d= -f2)
last=$(grep -o 'round=3 .*loss=[0-9.]*' r0.log | grep -o 'loss=[0-9.]*' | cut -d= -f2)
awk -v a="$first" -v b="$last" 'BEGIN { exit !(b < a) }' || { echo "la pérdida no baja: $first -> $last"; exit 1; }
[ -s c.bin ] || { echo "falta el checkpoint"; exit 1; }
"$BIN" inspect c.bin >/dev/null
echo "diloco_smoke | ok $f0 loss $first -> $last"
