"""Interfaz de Auralis para uso individual en 127.0.0.1. Solo biblioteca estándar."""

import argparse
import json
import os
from pathlib import Path
import secrets
import struct
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

DIST = Path(__file__).resolve().with_name("dist")
MAX_BODY = 256 * 1024
MAX_TURNS = 40
MAX_MESSAGE = 16_000
# Un checkpoint modificado hace menos de esto puede estar a medio escribir.
SETTLE_SECONDS = 3.0
SCAN_DEPTH = 5
TYPES = {
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json", ".svg": "image/svg+xml", ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg", ".gif": "image/gif", ".avif": "image/avif",
    ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf",
    ".otf": "font/otf", ".wasm": "application/wasm", ".webmanifest": "application/manifest+json",
}


class Problem(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def generation_params(data):
    tokens = data.get("max_tokens", 96)
    temperature = data.get("temperature", 0.7)
    if type(tokens) is not int or not 1 <= tokens <= 512:
        raise Problem(400, "max_tokens debe estar entre 1 y 512.")
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise Problem(400, "temperature debe estar entre 0 y 2.")
    return tokens, temperature


def clean_text(content):
    if not isinstance(content, str) or not content.strip() or "\0" in content:
        raise Problem(400, "Cada mensaje necesita texto válido.")
    if len(content) > MAX_MESSAGE:
        raise Problem(413, f"Máximo de {MAX_MESSAGE} caracteres por mensaje.")
    try:
        content.encode("utf-8")
    except UnicodeError:
        raise Problem(400, "El texto contiene caracteres inválidos.") from None
    return content.replace("\r\n", "\n").replace("\r", "\n")


def completion_input(data, memory_chars=MAX_MESSAGE):
    """Modo de continuación: el texto va tal cual, sin etiquetas de chat."""
    if not isinstance(data, dict):
        raise Problem(400, "Se esperaba un objeto JSON.")
    tokens, temperature = generation_params(data)
    return clean_text(data.get("prompt"))[-memory_chars:], tokens, temperature


END = "<|fin|>"


def cut_reply(text):
    """La respuesta en el texto generado: hasta END o, en modelos sin
    afinar, hasta la etiqueta del turno siguiente (sft::cut_reply)."""
    end = len(text)
    for stop in (END, "\nUsuario:", "\nSistema:", "\nAuralis:"):
        i = text.find(stop)
        if i >= 0:
            end = min(end, i)
    return text[:end].strip()


def chat_input(data, memory_chars=400):
    if not isinstance(data, dict):
        raise Problem(400, "Se esperaba un objeto JSON.")
    messages = data.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_TURNS:
        raise Problem(400, f"Envía entre 1 y {MAX_TURNS} mensajes.")
    tokens, temperature = generation_params(data)

    # El formato de Agent::reply en src/agent.rs y de auralis sft
    # (docs/sft.md): cada respuesta acaba en END. La memoria crece con el
    # contexto del modelo: 400 caracteres en C1 y más en modelos mayores.
    memory = ""
    for item in messages:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            raise Problem(400, "Se admite user o assistant en cada mensaje.")
        text = clean_text(item.get("content")).strip()
        if item["role"] == "user":
            memory = (memory + f"Usuario: {text}\n")[-memory_chars:]
        else:
            memory = (memory + f"Auralis: {text}{END}\n")[-memory_chars:]
    if messages[-1]["role"] != "user":
        raise Problem(400, "El último mensaje debe ser del usuario.")
    return memory + "Auralis: ", tokens, temperature


def read_alphabet(checkpoint):
    """Solo leer la cabecera y el alfabeto, nunca los pesos ni el estado de Adam.

    sample imprime decode(encode(prompt) + tokens). Los caracteres desconocidos
    se omiten o se codifican como <|unk|>. Quitar el prefijo original a ciegas
    podría devolver al chat todo el historial.
    """
    with checkpoint.open("rb") as stream:
        def read(n):
            data = stream.read(n)
            if len(data) != n:
                raise ValueError("Cabecera de checkpoint incompleta.")
            return data

        def integer():
            return struct.unpack("<I", read(4))[0]

        def string(limit):
            length = integer()
            if length > limit or stream.tell() + length > 16 * 1024 * 1024:
                raise ValueError("Vocabulario demasiado grande para esta interfaz.")
            return read(length).decode("utf-8")

        if read(8) not in (b"AURLIS02", b"AURLIS03"):
            raise ValueError("Se necesita un checkpoint AURLIS02 o AURLIS03.")
        vocab, _, _, _, _, _, kind = struct.unpack("<7I", read(28))
        if not 2 <= vocab <= 65536:
            raise ValueError("Tamaño de vocabulario incorrecto.")
        if kind == 0:
            return set(string(4 * vocab)), ""
        if kind != 1 or integer() != vocab:
            raise ValueError("Tokenizador incompatible.")
        alphabet = set()
        unknown = ""
        for _ in range(vocab):
            token = string(16384)
            if len(token) == 1:
                alphabet.add(token)
            elif token == "<|unk|>":
                unknown = token
        return alphabet, unknown


def read_header(checkpoint):
    """Dimensiones de la cabecera: vocab, n_embd, n_head, n_layer, block, n_ff."""
    with checkpoint.open("rb") as stream:
        data = stream.read(32)
    if len(data) != 32 or data[:8] not in (b"AURLIS02", b"AURLIS03"):
        raise ValueError("Se necesita un checkpoint AURLIS02 o AURLIS03.")
    return dict(zip(("vocab", "n_embd", "n_head", "n_layer", "block", "n_ff"),
                    struct.unpack("<6I", data[8:])))


def read_settings(path, limit=64 * 1024):
    """Ficheros clave=valor del entrenamiento (.architecture, .manifest)."""
    try:
        if path.stat().st_size > limit:
            return {}
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return {}
    return dict(line.split("=", 1) for line in lines if "=" in line)


def read_small(path, limit=4096):
    try:
        if path.stat().st_size <= limit:
            return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        pass
    return None


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return int(value) if value.is_integer() and abs(value) < 2**53 else value


def last_curve(path):
    """Última fila de curve.tsv (pasos, pérdida y bits por carácter de validación)."""
    text = read_small(path, 1024 * 1024)
    if not text:
        return None
    rows = [line.split("\t") for line in text.splitlines()]
    if len(rows) < 2:
        return None
    return {key: number(value) for key, value in zip(rows[0], rows[-1])}


class Model:
    def __init__(self, binary, checkpoint, timeout=120, name=None, lock=None, check=True):
        self.binary = Path(binary).resolve(strict=True)
        self.checkpoint = Path(checkpoint).resolve(strict=True)
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise ValueError("Indica un ejecutable de Auralis.")
        if os.name == "nt" and self.binary.suffix.lower() != ".exe":
            raise ValueError("En Windows usa auralis.exe.")
        if not self.checkpoint.is_file():
            raise ValueError("Se necesita un archivo de checkpoint.")
        self.name = name or self.checkpoint.stem
        self.timeout = timeout
        # Un solo proceso de generación a la vez: comparten la CPU.
        self.busy = lock or threading.Lock()
        self.version = None
        self.alphabet, self.unknown, self.block = set(), "", 128
        if check:
            self.load(wait=True)
            # Comprobar la carga real del checkpoint y del fichero .architecture.
            self._generate("Auralis ", 1, 0.7)

    @property
    def architecture(self):
        return Path(str(self.checkpoint) + ".architecture")

    def _version(self):
        return tuple((s.st_size, s.st_mtime_ns, s.st_ino)
                     for p in (self.binary, self.checkpoint, self.architecture)
                     if p.exists() for s in (p.stat(),))

    def load(self, wait=False):
        """Lee de nuevo el alfabeto si el entrenamiento guardó otra versión."""
        try:
            version = self._version()
        except OSError:
            raise Problem(503, "No se encuentra el checkpoint.") from None
        if version == self.version:
            return
        age = time.time() - max(entry[1] for entry in version) / 1e9
        if wait and 0 <= age < SETTLE_SECONDS:
            time.sleep(SETTLE_SECONDS - age)
            return self.load()
        if age < SETTLE_SECONDS:
            raise Problem(503, "El checkpoint se está guardando. Prueba en unos segundos.")
        try:
            alphabet, unknown = read_alphabet(self.checkpoint)
            block = read_header(self.checkpoint)["block"]
        except (OSError, ValueError, UnicodeError, struct.error):
            raise Problem(503, "El checkpoint no se puede leer todavía.") from None
        if self._version() != version:
            raise Problem(503, "El checkpoint se está guardando. Prueba en unos segundos.")
        self.alphabet, self.unknown, self.block = alphabet, unknown, block
        self.version = version

    def ready(self):
        try:
            self.load()
            return True
        except Problem:
            return False

    def memory_chars(self):
        # Unos 3 caracteres por token, como mínimo la memoria de Agent::reply.
        return max(400, min(4000, 3 * self.block))

    def info(self):
        folder = self.checkpoint.parent
        stat = self.checkpoint.stat()
        data = {"id": self.name, "file": self.checkpoint.name, "bytes": stat.st_size,
                "modified": int(stat.st_mtime)}
        try:
            data.update(read_header(self.checkpoint))
        except (OSError, ValueError):
            pass
        arch = read_settings(self.architecture)
        manifest = read_settings(Path(str(self.checkpoint) + ".manifest"))
        for key in ("normalization", "position", "embeddings", "output_scale"):
            if key in arch:
                data[key] = arch[key]
        for key in ("parameter_count", "global_step", "seed", "bpe_merges"):
            if number(manifest.get(key)) is not None:
                data[key] = number(manifest[key])
        total = number(read_small(folder / "total_steps"))
        if total is not None:
            data["total_steps"] = total
        data["finished"] = (folder / "finished").is_file()
        curve = last_curve(folder / "curve.tsv")
        if curve and "validation_bits_per_char" in curve:
            data["validation_bits_per_char"] = curve["validation_bits_per_char"]
            data["validation_step"] = curve.get("steps")
        return data

    def _generate(self, prompt, tokens, temperature, strip=True):
        # El CLI exige T > 0. sample_logits usa greedy cuando T <= 1e-6.
        command = [
            str(self.binary), "sample", str(self.checkpoint),
            "--seed", str(secrets.randbits(64)), "--tokens", str(tokens),
            "--temperature", str(max(1e-6, temperature)), "--prompt", prompt,
        ]
        try:
            process = subprocess.run(
                command, shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, timeout=self.timeout, check=True,
            )
        except subprocess.TimeoutExpired:
            raise Problem(504, "La generación agotó el tiempo. Reduce los tokens.") from None
        except (OSError, subprocess.CalledProcessError):
            raise Problem(502, "Auralis falló. Revisa el binario, el checkpoint y su arquitectura.") from None
        try:
            first, second, body = process.stdout.decode("utf-8").split("\n", 2)
        except (UnicodeError, ValueError):
            raise Problem(502, "Formato de salida de Auralis no reconocido.") from None
        prefix = "".join(c if c in self.alphabet else self.unknown for c in prompt)
        if (not first.startswith("sample | ckpt=") or not second.startswith("-- prompt=")
                or not prefix or not body.startswith(prefix)):
            raise Problem(502, "Auralis devolvió un formato de muestra inesperado.")
        text = body[len(prefix):]
        # sample termina con println!: solo sobra ese salto final.
        return text.strip() if strip else text.removesuffix("\n").rstrip()

    def reply(self, data):
        complete = isinstance(data, dict) and data.get("mode") == "complete"
        if isinstance(data, dict) and data.get("mode") not in (None, "chat", "complete"):
            raise Problem(400, "mode debe ser chat o complete.")
        if not self.busy.acquire(blocking=False):
            raise Problem(429, "Hay una generación en curso. Espera a que termine.")
        try:
            self.load()
            if complete:
                params = completion_input(data, self.memory_chars())
            else:
                params = chat_input(data, self.memory_chars())
            text = self._generate(*params, strip=not complete)
            if not complete:
                text = cut_reply(text)
            if not text.strip():
                raise Problem(502, "El modelo devolvió texto vacío. Prueba otra vez.")
            return text
        finally:
            self.busy.release()


class Catalog:
    """Checkpoints indicados y los que aparecen en las carpetas de entrenamiento.

    Las carpetas se vuelven a recorrer en cada consulta, así los modelos nuevos
    aparecen sin reiniciar el servidor. Se omiten las carpetas dry/ de ab_vocab.
    """

    def __init__(self, binary, checkpoints=(), roots=(), timeout=120):
        self.binary = Path(binary).resolve(strict=True)
        self.timeout = timeout
        self.lock = threading.Lock()
        self.cache = {}
        self.explicit = [Path(c).resolve(strict=True) for c in checkpoints]
        self.roots = [Path(r).resolve(strict=True) for r in roots]
        for root in self.roots:
            if not root.is_dir():
                raise ValueError(f"{root} no es una carpeta.")
        for checkpoint in self.explicit:
            if not checkpoint.is_file():
                raise ValueError("Se necesita un archivo de checkpoint.")

    def _found(self):
        seen = set()
        for checkpoint in self.explicit:
            if checkpoint not in seen:
                seen.add(checkpoint)
                yield checkpoint.stem, checkpoint
        for root in self.roots:
            prefix = root.name + "/" if len(self.roots) > 1 else ""
            for folder, dirs, files in os.walk(root):
                depth = len(Path(folder).relative_to(root).parts)
                dirs[:] = sorted(d for d in dirs if d != "dry" and not d.startswith(".")
                                 and depth < SCAN_DEPTH)
                for name in sorted(files):
                    path = Path(folder) / name
                    if (not name.endswith(".bin") or path in seen
                            or not Path(str(path) + ".architecture").is_file()):
                        continue
                    seen.add(path)
                    rel = path.relative_to(root)
                    parts = rel.parts[:-1] if name == "model.bin" and len(rel.parts) > 1 \
                        else rel.with_suffix("").parts
                    yield prefix + "/".join(parts), path

    def models(self):
        found, names = {}, set()
        for name, path in self._found():
            base, n = name, 2
            while name in names:
                name, n = f"{base} ({n})", n + 1
            names.add(name)
            model = self.cache.get(path)
            if model is None or model.name != name:
                try:
                    model = Model(self.binary, path, self.timeout, name, self.lock, check=False)
                except (OSError, ValueError):
                    continue
                self.cache[path] = model
            found[name] = model
        return found

    def get(self, name=None):
        models = self.models()
        if name is None:
            if not models:
                raise Problem(404, "No hay ningún checkpoint disponible todavía.")
            return self.default(models)
        if not isinstance(name, str) or name not in models:
            raise Problem(404, "Modelo desconocido. Actualiza la lista.")
        return models[name]

    def default(self, models=None):
        models = self.models() if models is None else models
        if not models:
            return None
        if self.explicit:
            return next(iter(models.values()))
        return max(models.values(), key=lambda m: m.checkpoint.stat().st_mtime)

    def listing(self):
        models = self.models()
        items = []
        for model in models.values():
            try:
                items.append(model.info())
            except OSError:
                continue
        default = self.default(models)
        return {"models": items, "default": default.name if default else None}


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port, catalog, dist=DIST):
        if isinstance(catalog, Model):
            single = catalog
            catalog = Catalog(single.binary, [single.checkpoint], timeout=single.timeout)
            catalog.lock = single.busy
            catalog.cache[single.checkpoint] = single
        self.catalog = catalog
        self.dist = Path(dist).resolve(strict=True)
        if not (self.dist / "index.html").is_file():
            raise ValueError("Falta dist/index.html junto a server.py.")
        super().__init__(("127.0.0.1", port), Handler)
        suffix = "" if self.server_port == 80 else f":{self.server_port}"
        self.hosts = {"127.0.0.1" + suffix, "localhost" + suffix}

    def get_request(self):
        connection, addr = super().get_request()
        connection.settimeout(12)
        return connection, addr


class Handler(BaseHTTPRequestHandler):
    server_version = "AuralisLocal"
    sys_version = ""

    def log_message(self, *args):
        pass  # No registrar mensajes ni direcciones solicitadas.

    def _respond(self, code, payload, mime=None):
        if mime is None:
            payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            mime = "application/json; charset=utf-8"
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; connect-src 'self'; img-src 'self' data: blob:; "
                         "style-src 'self' 'unsafe-inline'; font-src 'self' data:; "
                         "script-src 'self'; worker-src 'self' blob:; "
                         "object-src 'none'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _check_origin(self):
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if len(hosts) != 1 or hosts[0] not in self.server.hosts:
            raise Problem(403, "Host no permitido.")
        if origins or self.command == "POST":
            if origins != ["http://" + hosts[0]]:
                raise Problem(403, "Origen no permitido.")

    def _body(self):
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1:
            raise Problem(411, "Se necesita Content-Length.")
        length = lengths[0]
        if not length.isascii() or not length.isdecimal() or len(length) > 8:
            raise Problem(400, "Longitud no válida.")
        if int(length) > MAX_BODY:
            raise Problem(413, "Reduce el historial enviado.")
        if self.headers.get_content_type() != "application/json":
            raise Problem(415, "Se esperaba application/json.")
        try:
            raw = self.rfile.read(int(length))
            if len(raw) != int(length):
                raise ValueError()
            return json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            raise Problem(400, "JSON no válido.") from None

    def _serve(self):
        self._check_origin()
        if not self.path.startswith("/") or self.path.startswith("//") or "\\" in self.path:
            raise Problem(400, "Ruta inválida.")
        path = urlsplit(self.path).path
        if self.command == "POST":
            if path != "/api/chat":
                raise Problem(404, "Ruta desconocida.")
            data = self._body()
            name = data.get("model") if isinstance(data, dict) else None
            model = self.server.catalog.get(name)
            start = time.monotonic()
            text = model.reply(data)
            return self._respond(200, {"text": text, "model": model.name,
                                       "ms": round(1000 * (time.monotonic() - start))})
        if path == "/api/status":
            model = self.server.catalog.default()
            return self._respond(200, {"ready": bool(model and model.ready()),
                                       "model": model.name if model else None})
        if path == "/api/models":
            return self._respond(200, self.server.catalog.listing())
        root = self.server.dist
        try:
            name = unquote(path, errors="strict")[1:] or "index.html"
            if "\\" in name or ":" in name or name.startswith("/"):
                raise ValueError()
            item = (root / name).resolve(strict=True)
            mime = TYPES.get(item.suffix.lower())
            if not mime or not item.is_relative_to(root) or not item.is_file():
                raise ValueError()
            content = item.read_bytes()
        except (ValueError, OSError, RuntimeError):
            raise Problem(404, "Archivo no encontrado.") from None
        return self._respond(200, content, mime)

    def do_GET(self):
        try:
            try:
                self._serve()
            except Problem as exc:
                self._respond(exc.status, {"error": str(exc)})
        except (ConnectionError, TimeoutError):
            pass

    do_POST = do_HEAD = do_GET


def main():
    parser = argparse.ArgumentParser(description="Auralis en tu navegador")
    parser.add_argument("--bin", required=True, help="Ruta al ejecutable de Auralis")
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="Checkpoint .bin de Auralis (se puede repetir)")
    parser.add_argument("--runs", action="append", default=[],
                        help="Carpeta de entrenamientos; se recorre en cada consulta")
    parser.add_argument("--port", type=int, default=8765, help="Puerto local (8765)")
    parser.add_argument("--timeout", type=int, default=120, help="Segundos por generación")
    args = parser.parse_args()
    if not args.checkpoint and not args.runs:
        parser.error("Indica --checkpoint o --runs.")
    if not 1 <= args.port <= 65535 or not 1 <= args.timeout <= 600:
        parser.error("Puerto o tiempo máximo fuera de rango.")
    try:
        catalog = Catalog(args.bin, args.checkpoint, args.runs, args.timeout)
        for path in catalog.explicit:
            # Comprobar la carga real de cada checkpoint indicado.
            Model(catalog.binary, path, args.timeout, lock=catalog.lock)
        models = catalog.models()
        with LocalServer(args.port, catalog) as server:
            print(f"Auralis · {len(models)} modelos · http://127.0.0.1:{server.server_port}/",
                  flush=True)
            server.serve_forever()
    except (OSError, ValueError, Problem) as exc:
        parser.exit(1, f"No se pudo iniciar Auralis. {exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
