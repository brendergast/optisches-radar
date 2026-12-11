#!/usr/bin/env python3
"""Fragt die Kamera per ONVIF ab: Geräteinfo, Dienste, Profile, PTZ, Imaging.

Zugangsdaten kommen aus camera.url in config(.local).yaml und werden nicht ausgegeben.
"""
import argparse
import datetime
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radar.config import load_config  # noqa: E402
from radar.onvif import Onvif, OnvifError, creds_from_rtsp  # noqa: E402


def mask(uri):
    return re.sub(r"//[^/@]*@", "//***@", uri or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    cam = load_config()["camera"]
    host, user, pw = creds_from_rtsp(cam["url"])
    port = args.port or cam.get("onvif_port", 8000)
    o = Onvif(host, user, pw, port=port)

    cam_time, typ = o.system_time()
    diff = (cam_time - datetime.datetime.utcnow()).total_seconds()
    print(f"ONVIF {host}:{port}")
    print(f"  Kamerazeit (UTC): {cam_time}  Abweichung: {diff:+.0f} s  Typ: {typ}")

    try:
        info = o.device_information()
    except OnvifError as e:
        print(f"  Anmeldung fehlgeschlagen: {e}")
        return 1
    print("  Gerät:", ", ".join(f"{k}={v}" for k, v in info.items() if k != "SerialNumber"))

    svc = o.services()
    print("  Dienste:")
    for ns, url in svc.items():
        print(f"    {ns.split('/')[-2]:<10} {url}")

    media = svc.get("http://www.onvif.org/ver10/media/wsdl")
    ptz = svc.get("http://www.onvif.org/ver20/ptz/wsdl")
    img = svc.get("http://www.onvif.org/ver20/imaging/wsdl")

    profiles = o.profiles(media) if media else []
    print("  Profile:")
    for p in profiles:
        print(f"    {p['token']}: {p.get('encoding')} {p.get('resolution')} @{p.get('fps')} fps, PTZ={p['ptz']}")
        try:
            print(f"      {mask(o.stream_uri(media, p['token']))}")
        except OnvifError as e:
            print(f"      Stream-URI: {e}")

    if ptz:
        try:
            for n in o.ptz_nodes(ptz):
                print(f"  PTZ-Node {n['token']}: {', '.join(n['spaces']) or '-'}; Presets max {n['max_presets']}, Home {n['home']}")
            if profiles:
                pr = o.ptz_presets(ptz, profiles[0]["token"])
                print(f"  PTZ-Presets: {pr or 'keine'}")
        except OnvifError as e:
            print(f"  PTZ: {e}")
    else:
        print("  PTZ: nicht angeboten")

    if img and profiles and profiles[0].get("source"):
        try:
            s = o.imaging_settings(img, profiles[0]["source"])
            print("  Imaging:", ", ".join(f"{k}={v}" for k, v in s.items()))
        except OnvifError as e:
            print(f"  Imaging: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
