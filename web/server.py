"""Interfaz de Auralis para uso individual en 127.0.0.1. Solo biblioteca estándar."""

import argparse
import json
import os
from pathlib import Path
import secrets
import struct
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

DIST = Path(__file__).resolve().with_name("dist")
MAX_BODY = 256 * 1024
MAX_TURNS = 40
MAX_MESSAGE = 16_000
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


def chat_input(data):
    if not isinstance(data, dict):
        raise Problem(400, "Se esperaba un objeto JSON.")
    messages = data.get("messages")
    tokens = data.get("max_tokens", 96)
    temperature = data.get("temperature", 0.7)
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_TURNS:
        raise Problem(400, f"Envía entre 1 y {MAX_TURNS} mensajes.")
    if type(tokens) is not int or not 1 <= tokens <= 512:
        raise Problem(400, "max_tokens debe estar entre 1 y 512.")
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise Problem(400, "temperature debe estar entre 0 y 2.")

    # Usar el formato y la longitud de memoria de Agent::reply en src/agent.rs.
    memory = ""
    for item in messages:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            raise Problem(400, "Se admite user o assistant en cada mensaje.")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip() or "\0" in content:
            raise Problem(400, "Cada mensaje necesita texto válido.")
        if len(content) > MAX_MESSAGE:
            raise Problem(413, f"Máximo de {MAX_MESSAGE} caracteres por mensaje.")
        try:
            content.encode("utf-8")
        except UnicodeError:
            raise Problem(400, "El texto contiene caracteres inválidos.") from None
        text = content.strip().replace("\r\n", "\n").replace("\r", "\n")
        label = "Usuario" if item["role"] == "user" else "Auralis"
        memory = (memory + f"{label}: {text}\n")[-400:]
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


class Model:
    def __init__(self, binary, checkpoint, timeout=120):
        self.binary = Path(binary).resolve(strict=True)
        self.checkpoint = Path(checkpoint).resolve(strict=True)
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise ValueError("Indica un ejecutable de Auralis.")
        if os.name == "nt" and self.binary.suffix.lower() != ".exe":
            raise ValueError("En Windows usa auralis.exe.")
        if not self.checkpoint.is_file():
            raise ValueError("Se necesita un archivo de checkpoint.")
        self.name = self.checkpoint.stem
        self.timeout = timeout
        self.busy = threading.Lock()
        self.version = self._version()
        self.alphabet, self.unknown = read_alphabet(self.checkpoint)
        # Comprobar la carga real del checkpoint y del fichero .architecture.
        self._generate("Auralis ", 1, 0.7)

    def _version(self):
        architecture = Path(str(self.checkpoint) + ".architecture")
        return tuple((s.st_size, s.st_mtime_ns, s.st_ino)
                     for p in (self.binary, self.checkpoint, architecture)
                     if p.exists() for s in (p.stat(),))

    def ready(self):
        try:
            return self._version() == self.version
        except OSError:
            return False

    def _generate(self, prompt, tokens, temperature):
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
        return body[len(prefix):].strip()

    def reply(self, data):
        params = chat_input(data)
        if not self.busy.acquire(blocking=False):
            raise Problem(429, "Hay una generación en curso. Espera a que termine.")
        try:
            if not self.ready():
                raise Problem(503, "Ha cambiado el modelo. Reinicia el servidor.")
            text = self._generate(*params)
            if not text:
                raise Problem(502, "El modelo devolvió texto vacío. Prueba otra vez.")
            return text
        finally:
            self.busy.release()


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port, model, dist=DIST):
        self.model = model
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
            return self._respond(200, {"text": self.server.model.reply(self._body())})
        if path == "/api/status":
            return self._respond(200, {"ready": self.server.model.ready(), "model": self.server.model.name})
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
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .bin de Auralis")
    parser.add_argument("--port", type=int, default=8765, help="Puerto local (8765)")
    parser.add_argument("--timeout", type=int, default=120, help="Segundos por generación")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.timeout <= 600:
        parser.error("Puerto o tiempo máximo fuera de rango.")
    try:
        model = Model(args.bin, args.checkpoint, args.timeout)
        with LocalServer(args.port, model) as server:
            print(f"Auralis · {model.name} · http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except (OSError, ValueError, Problem) as exc:
        parser.exit(1, f"No se pudo iniciar Auralis. {exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
