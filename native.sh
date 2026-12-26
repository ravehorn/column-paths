#!/bin/sh
# Use a fresh directory made by interoperability.py. The two native commands
# must be on PATH. Only this synthetic fixture belongs in this check.
set -eu
cd "$1"
for level in 0 1 2 3
do
    base="l$level"
    db="$base.vcobj"
    test -f "$base.ids" && test -f "$base.json" && test ! -e "$db" || exit 2
    vc_object_ingest --author smoke-test --db "$db" --point-collections "$base.json"
    while read -r key id
    do
        vc_object_export --db "$db" --uuid "$id" --output "export-$base-$key.json" < /dev/null
    done < "$base.ids"
    # A second ingestion should collide with the identity in this store.
    if vc_object_ingest --author smoke-test --db "$db" --point-collections "$base.json" > "repeat-$base.log" 2>&1
    then
        echo 'Duplicate import was accepted' >&2
        exit 1
    fi
    # A conflicting explicit coordinate context must fail in a NEW store, too.
    test ! -e "mismatch-$db" || exit 2
    if vc_object_ingest --author smoke-test --db "mismatch-$db" --point-collections "$base.json" \
        --volume-uuid different --scale-factor 1 > "frame-$base.log" 2>&1
    then
        echo 'Conflicting frame was accepted' >&2
        exit 1
    fi
done
