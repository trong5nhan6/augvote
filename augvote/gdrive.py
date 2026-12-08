"""Minimal Google Drive sync by folder ID (works in Colab after `auth.authenticate_user()`).

    from augvote import gdrive
    svc = gdrive.service()                                  # Colab login prompt
    gdrive.download_by_name(svc, FOLDER_ID, "augvote_data.zip", "/content/augvote_data.zip")
    gdrive.sync_up(svc, "/content/results", FOLDER_ID, "results")    # mirror a local tree
    gdrive.sync_down(svc, FOLDER_ID, "results", "/content/results")  # resume after disconnect

Files are matched by name inside each folder. Uploading a file that already exists replaces its
content in place, so the Drive file ID and share links stay the same.
"""
from __future__ import annotations

import io
import os
from typing import Dict, Optional

FOLDER_MIME = "application/vnd.google-apps.folder"


def service():
    """Inside a Colab notebook cell: shows the Google login. In a subprocess (e.g. run_grid
    started with `!python ...`): reuses the credentials that login stored (application default
    credentials), so authenticate in the notebook first."""
    try:
        get_ipython  # noqa: F821  (only defined inside IPython / the notebook kernel)
        from google.colab import auth
        auth.authenticate_user()
    except (NameError, ImportError):
        pass
    import google.auth
    from googleapiclient.discovery import build

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _q(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'")


def list_children(svc, folder_id: str) -> Dict[str, dict]:
    out, token = {}, None
    while True:
        r = svc.files().list(q=f"'{folder_id}' in parents and trashed = false",
                             fields="nextPageToken, files(id, name, mimeType, size, modifiedTime)",
                             pageSize=1000, pageToken=token, supportsAllDrives=True,
                             includeItemsFromAllDrives=True).execute()
        for f in r.get("files", []):
            out[f["name"]] = f
        token = r.get("nextPageToken")
        if not token:
            return out


def find(svc, parent_id: str, name: str) -> Optional[dict]:
    r = svc.files().list(q=f"'{parent_id}' in parents and name = '{_q(name)}' and trashed = false",
                         fields="files(id, name, mimeType, size)", supportsAllDrives=True,
                         includeItemsFromAllDrives=True).execute()
    files = r.get("files", [])
    return files[0] if files else None


def ensure_folder(svc, parent_id: str, name: str) -> str:
    f = find(svc, parent_id, name)
    if f:
        return f["id"]
    meta = {"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]}
    return svc.files().create(body=meta, fields="id", supportsAllDrives=True).execute()["id"]


def ensure_path(svc, root_id: str, rel: str) -> str:
    fid = root_id
    for part in [p for p in rel.replace("\\", "/").split("/") if p]:
        fid = ensure_folder(svc, fid, part)
    return fid


def upload(svc, local_path: str, parent_id: str, name: Optional[str] = None,
           existing: Optional[dict] = None) -> str:
    from googleapiclient.http import MediaFileUpload

    name = name or os.path.basename(local_path)
    media = MediaFileUpload(local_path, resumable=os.path.getsize(local_path) > 5 * 2**20)
    existing = existing if existing is not None else find(svc, parent_id, name)
    if existing:
        return svc.files().update(fileId=existing["id"], media_body=media, fields="id",
                                  supportsAllDrives=True).execute()["id"]
    meta = {"name": name, "parents": [parent_id]}
    return svc.files().create(body=meta, media_body=media, fields="id",
                              supportsAllDrives=True).execute()["id"]


def download(svc, file_id: str, local_path: str, verbose: bool = True):
    from googleapiclient.http import MediaIoBaseDownload

    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    req = svc.files().get_media(fileId=file_id, supportsAllDrives=True)
    with io.FileIO(local_path, "wb") as fh:
        dl = MediaIoBaseDownload(fh, req, chunksize=64 * 2**20)
        done = False
        while not done:
            status, done = dl.next_chunk()
            if verbose and status:
                print(f"\r  {os.path.basename(local_path)}: {100 * status.progress():.0f}%", end="")
    if verbose:
        print()


def download_by_name(svc, folder_id: str, name: str, local_path: str) -> bool:
    f = find(svc, folder_id, name)
    if not f:
        return False
    if os.path.exists(local_path) and str(os.path.getsize(local_path)) == f.get("size"):
        print(f"{name}: already downloaded")
        return True
    download(svc, f["id"], local_path)
    return True


def sync_up(svc, local_dir: str, root_id: str, rel: str = "", only_newer: bool = True) -> int:
    """Mirror local_dir into <root>/<rel>/ (creates folders, replaces changed files)."""
    n = 0
    cache: Dict[str, Dict[str, dict]] = {}
    for root, _, files in os.walk(local_dir):
        sub = os.path.relpath(root, local_dir)
        target = ensure_path(svc, root_id, os.path.join(rel, sub) if sub != "." else rel)
        if target not in cache:
            cache[target] = list_children(svc, target)
        for f in files:
            p = os.path.join(root, f)
            ex = cache[target].get(f)
            if only_newer and ex and ex.get("size") == str(os.path.getsize(p)):
                continue
            upload(svc, p, target, f, existing=ex or {})
            n += 1
    return n


def sync_down(svc, root_id: str, rel: str, local_dir: str) -> int:
    """Download <root>/<rel>/ recursively into local_dir (skips files of identical size)."""
    folder = root_id
    for part in [p for p in rel.replace("\\", "/").split("/") if p]:
        f = find(svc, folder, part)
        if not f:
            return 0
        folder = f["id"]
    n = 0

    def walk(fid: str, dst: str):
        nonlocal n
        for name, f in list_children(svc, fid).items():
            p = os.path.join(dst, name)
            if f["mimeType"] == FOLDER_MIME:
                walk(f["id"], p)
            elif not (os.path.exists(p) and str(os.path.getsize(p)) == f.get("size")):
                download(svc, f["id"], p, verbose=False)
                n += 1

    walk(folder, local_dir)
    return n
