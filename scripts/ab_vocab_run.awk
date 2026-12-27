# Read one seed's segment logs in order. Never coerce absent metrics to zero.
function fail(msg) {
    print FILENAME ": " msg > "/dev/stderr"
    failed = 1
    exit 1
}
function field(name, optional,    i, prefix, count, value) {
    prefix = name "="
    for (i = 3; i <= NF; i++) {
        if (index($i, prefix) == 1) {
            count++
            value = substr($i, length(prefix) + 1)
        }
    }
    if (!count && optional) return ""
    if (count != 1 || value == "") fail("campo ausente o duplicado: " name)
    return value
}
function number(name,    v) {
    v = field(name)
    if (v !~ /^[0-9]+([.][0-9]+)?$/ || v + 0 > 1e30) fail("valor inválido: " name)
    return v
}
function positive(name,    v) {
    v = number(name)
    if (v !~ /^[1-9][0-9]*$/) fail("entero positivo inválido: " name)
    return v
}
function coverage(    n) {
    n = positive("windows")
    if (field("total_windows", 1) == "") return "full"
    if (positive("total_windows") + 0 <= n + 0) fail("número de ventanas inválido")
    number("stderr")
    return "sample-" n
}
function complete() {
    if (headers != 1 || experiments != 1 || architectures != 1 || summaries != 1 || validations != 1 || tests != 1)
        fail("tramo incompleto o repetido")
    if (zero != (variant ~ /\+zeroinit$/ && start_step == 0) || scaled_lr != (variant ~ /\+emblr01$/))
        fail("receta de salida o LR del embedding incorrecta")
}
{ sub(/\r$/, "") }
FNR == 1 {
    if (NR > 1) complete()
    headers = experiments = architectures = summaries = validations = tests = 0
    zero = scaled_lr = 0
    start_step = previous + 0
    end_step = FILENAME
    sub(/^.*\/segment-/, "", end_step)
    sub(/\.log$/, "", end_step)
    if (end_step !~ /^[0-9]+$/ || end_step + 0 <= previous || end_step + 0 > total)
        fail("nombre de tramo inválido")
}
/^Auralis train \| / {
    headers++
    steps = positive("steps")
    if ("s" field("seed") != "s" seed || steps + start_step != end_step + 0)
        fail("semilla o secuencia de pasos incoherente")
    if (positive("bpe_merges") != merges) fail("BPE no corresponde a la variante")
    vocab = positive("vocab")
    chars = positive("chars")
    tokens = positive("tokens")
    split_id = field("split")
    lr = number("lr")
    batch = positive("effective_batch")
}
/^experiment \| / {
    experiments++
    if ("s" field("seed") != "s" seed) fail("semilla distinta en experiment")
    dataset = field("dataset")
    if (dataset !~ /^[a-f0-9]+$/ || length(dataset) != 16) fail("huella de datos inválida")
}
/^architecture \| / {
    architectures++
    arch = field("fingerprint")
    block = positive("block")
    if (field("embeddings", 1) != (variant ~ /-tied/ ? "tied" : "") ||
        field("output_scale", 1) != (variant ~ /\+scaled$/ ? "inv_sqrt_d" : ""))
        fail("arquitectura distinta de la variante")
}
/^init \| output=zero$/ { zero++ }
/^optimizer \| embedding_lr_scale=/ {
    if (number("embedding_lr_scale") + 0 != 0.1) fail("LR del embedding inesperado")
    scaled_lr++
}
/^validation \| / {
    validations++
    val = number("bits_per_char")
    windows = coverage()
}
/^test \| / {
    tests++
    if (end_step + 0 != total) {
        if ($3 != "skipped") fail("test antes del último tramo")
        next
    }
    test = number("bits_per_char")
    loss = number("loss")
    if (coverage() != "full" && loss + 0 > 0)
        uncertainty = sprintf(" ± %.4f", number("stderr") * test / loss)
}
/^run_summary \| / {
    summaries++
    if (positive("optimizer_steps") != end_step + 0) fail("optimizer_steps no coincide con el tramo")
    params = positive("params")
    if (arch != field("architecture_fingerprint")) fail("huella de arquitectura incoherente")
    if (positive("train_tokens") + 0 != steps * batch * block) fail("train_tokens incoherente")
    identity = dataset FS split_id FS lr FS vocab FS tokens FS chars FS params FS arch FS batch
    if (previous && identity != first) fail("cambio de configuración entre tramos")
    first = identity
    seconds = number("train_seconds")
    if (seconds + 0 <= 0) fail("train_seconds nulo")
    elapsed += seconds
    processed += steps * batch * block
    previous = end_step + 0
}
END {
    if (failed) exit 1
    complete()
    if (previous != total || test == "") fail("falta el último tramo")
    cpt = chars / tokens
    rate = processed / elapsed
    printf "%s|%s|%s|%s|%.4f|%d|%s|%s|%s|%.0f|%.0f|%s|%s|%s|%s|%s|%.12g|%.12g\n", \
        variant, seed, vocab, params, cpt, total, val, test, uncertainty, rate, rate * cpt, \
        dataset, split_id, lr, windows, arch, processed * cpt, processed * cpt / total
}
