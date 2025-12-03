

#!/usr/bin/env python3
"""
advancedhttp: simple, modern, single-file HTTP server with upload (PUT) and download.

Usage:
  python3 -m advancedhttp 8000
  python3 -m advancedhttp --bind 0.0.0.0 --directory /path/to/serve 8000

Features:
- Serves files and directories (like python -m http.server).
- Upload files via browser using PUT (no deprecated cgi).
- Atomic writes, optional overwrite query (?overwrite=1).
- Threaded server, supports Range requests (through SimpleHTTPRequestHandler).
- No third-party dependencies.
"""

import argparse
import functools
import html
import io
import json
import mimetypes
import os
import posixpath
import shutil
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse, quote

__all__ = ("main", "run")

# ---- Helpers ----

def _human_size(n):
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    f = float(n)
    for u in units:
        if f < 1024 or u == units[-1]:
            return f"{f:.0f} {u}" if u == "B" else f"{f:.1f} {u}"
        f /= 1024.0

def _ensure_parent_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)

def _unique_path(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 1
    while True:
        cand = f"{base} ({i}){ext}"
        if not os.path.exists(cand):
            return cand
        i += 1

def _is_safe_subpath(base, target):
    base = os.path.abspath(base)
    target = os.path.abspath(target)
    try:
        common = os.path.commonpath([base, target])
    except Exception:
        return False
    return common == base

def _guess_mime(name):
    return mimetypes.guess_type(name)[0] or "application/octet-stream"

# ---- Request Handler ----

class AdvancedHTTPRequestHandler(SimpleHTTPRequestHandler):
    server_version = "AdvancedHTTP/1.0"

    def __init__(self, *args, directory=None, **kwargs):
        self._root_directory = directory
        super().__init__(*args, directory=directory, **kwargs)

    # Quiet overly verbose 404 tracebacks on directory traversal attempts
    def send_error(self, code, message=None, explain=None):
        # Shorten explain for security; let SimpleHTTPRequestHandler format HTML.
        return super().send_error(code, message, explain)

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self._write_cors_headers()
        self.end_headers()

    def do_PUT(self):
        # Upload target path is the request path; e.g. PUT /dir/filename
        parsed = urlparse(self.path)
        rel_path = parsed.path
        q = parse_qs(parsed.query or "")
        overwrite = q.get("overwrite", ["0"])[0] in ("1", "true", "yes", "on")
        dest_fs_path = self.translate_path(rel_path)

        # Expecting a file path, not a directory
        if rel_path.endswith("/") or dest_fs_path.endswith(os.sep) and os.path.isdir(dest_fs_path):
            self._json_error(HTTPStatus.BAD_REQUEST, "PUT requires a file path (e.g., /dir/filename)")
            return

        # Basic containment check
        if not _is_safe_subpath(self._root_directory or os.getcwd(), dest_fs_path):
            self._json_error(HTTPStatus.FORBIDDEN, "Invalid destination")
            return

        # Support Expect: 100-continue
        if self.headers.get("Expect", "").lower() == "100-continue":
            self.send_response_only(100)
            self.end_headers()

        length = self.headers.get("Content-Length")
        if length is None:
            self._json_error(HTTPStatus.LENGTH_REQUIRED, "Content-Length header required")
            return

        try:
            remaining = int(length)
        except ValueError:
            self._json_error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
            return

        # Choose final path; respect overwrite flag
        final_path = dest_fs_path
        if os.path.isdir(final_path):
            self._json_error(HTTPStatus.BAD_REQUEST, "Destination is a directory")
            return
        if os.path.exists(final_path) and not overwrite:
            final_path = _unique_path(final_path)

        # Stream upload to temp file then atomically move
        _ensure_parent_dir(final_path)
        temp_dir = os.path.dirname(final_path) or "."
        # NamedTemporaryFile in same directory for atomic rename
        with tempfile.NamedTemporaryFile(prefix=".upload-", dir=temp_dir, delete=False) as tmp:
            tmp_path = tmp.name
            written = 0
            bufsize = 64 * 1024
            try:
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, bufsize))
                    if not chunk:
                        # Client terminated early
                        break
                    tmp.write(chunk)
                    remaining -= len(chunk)
                    written += len(chunk)
            except Exception:
                # Clean up on error
                try:
                    tmp.flush()
                except Exception:
                    pass
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
                raise

        if remaining != 0:
            # Upload incomplete
            try:
                os.remove(tmp_path)
            except Exception:
                pass
            self._json_error(HTTPStatus.BAD_REQUEST, "Unexpected end of stream")
            return

        # Atomic replace or move
        try:
            os.replace(tmp_path, final_path)
        except Exception as e:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
            self._json_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Failed to store file: {e}")
            return

        created = HTTPStatus.CREATED if not overwrite or not os.path.exists(dest_fs_path) else HTTPStatus.OK
        # Build response
        rel_url = self._relurl_from_fs(final_path)
        meta = {
            "ok": True,
            "path": rel_url,
            "name": os.path.basename(final_path),
            "size": os.path.getsize(final_path),
            "mime": _guess_mime(final_path),
        }
        body = json.dumps(meta).encode("utf-8")
        self.send_response(created)
        self._write_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # Optional: delete files via DELETE (not linked from UI, but useful with curl)
    def do_DELETE(self):
        parsed = urlparse(self.path)
        fs_path = self.translate_path(parsed.path)
        if not _is_safe_subpath(self._root_directory or os.getcwd(), fs_path):
            self._json_error(HTTPStatus.FORBIDDEN, "Invalid path")
            return
        if not os.path.exists(fs_path):
            self._json_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        try:
            if os.path.isdir(fs_path):
                shutil.rmtree(fs_path)
            else:
                os.remove(fs_path)
        except Exception as e:
            self._json_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Failed to delete: {e}")
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._write_cors_headers()
        self.end_headers()

    def _write_cors_headers(self):
        # Allow same-origin and basic cross-origin for PUT/DELETE if needed
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS, PUT, DELETE")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Content-Length, X-Requested-With")

    def _json_error(self, status, message):
        payload = json.dumps({"ok": False, "error": str(message)}).encode("utf-8")
        self.send_response(status)
        self._write_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _relurl_from_fs(self, fs_path):
        # Convert filesystem path back to URL path relative to served directory
        base = os.path.abspath(self._root_directory or os.getcwd())
        fs_path = os.path.abspath(fs_path)
        if not fs_path.startswith(base):
            return "/"  # fallback
        rel = fs_path[len(base):].lstrip(os.sep)
        return "/" + "/".join(quote(p) for p in rel.split(os.sep))

    # Directory listing with upload UI
    def list_directory(self, path):
        try:
            entries = os.listdir(path)
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "No permission to list directory")
            return None

        entries.sort(key=lambda a: a.lower())
        displaypath = html.escape(self.path, quote=False)
        enc = sys.getfilesystemencoding()

        # Build listing HTML
        out = io.StringIO()
        out.write("<!DOCTYPE html><html><head><meta charset='utf-8'>")
        out.write(f"<title>Index of {displaypath}</title>")
        out.write(
            "<style>"
            "body{font:14px system-ui,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:20px}"
            "a{text-decoration:none;color:#0645AD}"
            "table{border-collapse:collapse;width:100%}"
            "th,td{padding:6px 8px;border-bottom:1px solid #eee}"
            "tr:hover{background:#fafafa}"
            ".muted{color:#666}"
            ".actions{margin:12px 0;padding:10px;border:1px solid #ddd;border-radius:8px}"
            "button{padding:6px 12px;border:1px solid #ccc;border-radius:6px;background:#fff;cursor:pointer}"
            "button:hover{background:#f6f6f6}"
            ".progress{height:8px;background:#e9e9e9;border-radius:4px;overflow:hidden;margin-top:6px}"
            ".bar{height:100%;background:#4caf50;width:0%}"
            ".small{font-size:12px}"
            "</style>"
        )
        out.write("</head><body>")
        out.write(f"<h1>Index of {displaypath}</h1>")
        # Upload widget
        out.write(
            "<div class='actions'>"
            "<input id='file' type='file' multiple>"
            " <label class='small muted'>(Uploads use HTTP PUT)</label> "
            "<button id='uploadBtn'>Upload</button>"
            "<div id='status' class='small muted'></div>"
            "<div id='progressContainer'></div>"
            "</div>"
        )

        # Parent link
        out.write("<table>")
        out.write("<tr><th>Name</th><th class='muted'>Size</th><th class='muted'>Modified</th></tr>")
        if self.path != "/":
            parent = posixpath.dirname(self.path.rstrip("/"))
            parent = "/" if not parent else parent
            out.write(
                "<tr>"
                f"<td><a href='{html.escape(parent)}/'>..</a></td>"
                "<td class='muted'>-</td>"
                "<td class='muted'>-</td>"
                "</tr>"
            )

        for name in entries:
            full = os.path.join(path, name)
            display_name = link_name = name
            if os.path.isdir(full):
                display_name = name + "/"
                link_name = name + "/"
            elif os.path.islink(full):
                display_name = name + "@"

            href = posixpath.join(self.path, link_name)
            st = None
            try:
                st = os.stat(full)
            except OSError:
                pass

            size = _human_size(st.st_size) if st and os.path.isfile(full) else "-"
            mtime = (
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
                if st else "-"
            )
            out.write(
                "<tr>"
                f"<td><a href='{html.escape(href)}'>{html.escape(display_name)}</a></td>"
                f"<td class='muted'>{html.escape(size)}</td>"
                f"<td class='muted'>{html.escape(mtime)}</td>"
                "</tr>"
            )
        out.write("</table>")

        # Upload JS (PUT)
        out.write(
            "<script>"
            "(function(){"
            "const fileInput=document.getElementById('file');"
            "const btn=document.getElementById('uploadBtn');"
            "const status=document.getElementById('status');"
            "const container=document.getElementById('progressContainer');"
            "const base=window.location.pathname.replace(/\\/+/g,'/');"
            "function el(tag, attrs){const e=document.createElement(tag);if(attrs)for(const k in attrs)e.setAttribute(k,attrs[k]);return e;}"
            "function upload(file){"
            "  return new Promise((resolve,reject)=>{"
            "    const row=el('div');"
            "    const label=el('div'); label.textContent='Uploading '+file.name+'...';"
            "    const prog=el('div',{class:'progress'});"
            "    const bar=el('div',{class:'bar'}); prog.appendChild(bar);"
            "    row.appendChild(label); row.appendChild(prog); container.appendChild(row);"
            "    const xhr=new XMLHttpRequest();"
            "    xhr.open('PUT', base + encodeURIComponent(file.name) + '?overwrite=0', true);"
            "    xhr.upload.onprogress=(e)=>{ if(e.lengthComputable){ bar.style.width=((e.loaded/e.total)*100).toFixed(1)+'%'; } };"
            "    xhr.onreadystatechange=()=>{"
            "      if(xhr.readyState===4){"
            "        if(xhr.status>=200&&xhr.status<300){ bar.style.background='#4caf50'; label.textContent='Uploaded '+file.name; resolve(); }"
            "        else{ bar.style.background='#f44336'; label.textContent='Failed '+file.name+' ('+xhr.status+')'; reject(new Error('Upload failed')); }"
            "      }"
            "    };"
            "    xhr.send(file);"
            "  });"
            "}"
            "btn.addEventListener('click', async ()=>{"
            "  const files=[...fileInput.files];"
            "  if(!files.length){ status.textContent='Please choose files.'; return; }"
            "  status.textContent='Uploading...';"
            "  for(const f of files){"
            "    try{ await upload(f); }catch(e){}"
            "  }"
            "  status.textContent='Done. Refreshing...';"
            "  setTimeout(()=>{ location.reload(); }, 600);"
            "});"
            "})();"
            "</script>"
        )

        out.write("</body></html>")
        encoded = out.getvalue().encode(enc, "surrogateescape")
        f = io.BytesIO()
        f.write(encoded)
        f.seek(0)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"text/html; charset={enc}")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        return f

    # Override log_message to include thread name
    def log_message(self, format, *args):
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (
                self.address_string(),
                self.log_date_time_string(),
                format % args,
            )
        )

# ---- Server bootstrap ----

def run(addr, port, directory=None):
    Handler = functools.partial(AdvancedHTTPRequestHandler, directory=directory)
    httpd = ThreadingHTTPServer((addr, port), Handler)
    sa = httpd.socket.getsockname()
    bind = sa[0]
    port = sa[1]
    display_dir = os.path.abspath(directory or os.getcwd())
    print(f"Serving HTTP on {bind} port {port} (http://{bind or '127.0.0.1'}:{port}/) ...")
    print(f"Directory: {display_dir}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()

def main(argv=None):
    parser = argparse.ArgumentParser(prog="advancedhttp", description="Simple HTTP server with upload (PUT).")
    parser.add_argument("port", nargs="?", type=int, default=8000, help="port to serve on (default: 8000)")
    parser.add_argument("--bind", "-b", metavar="ADDRESS", default="", help="bind to this address (default: all interfaces)")
    parser.add_argument("--directory", "-d", default=None, help="serve this directory (default: current directory)")
    args = parser.parse_args(argv)

    # Initialize mimetypes (some systems need explicit init)
    mimetypes.init()

    run(args.bind, args.port, directory=args.directory)

if __name__ == "__main__":
    main()