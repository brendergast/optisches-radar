"""Minimaler ONVIF-Client (nur Standardbibliothek), SOAP 1.2 mit WS-Security UsernameToken (Digest)."""
import base64
import datetime
import hashlib
import os
import re
import urllib.request
from urllib.parse import unquote, urlparse
from xml.etree import ElementTree as ET

NS = {
    "s": "http://www.w3.org/2003/05/soap-envelope",
    "tds": "http://www.onvif.org/ver10/device/wsdl",
    "trt": "http://www.onvif.org/ver10/media/wsdl",
    "tptz": "http://www.onvif.org/ver20/ptz/wsdl",
    "timg": "http://www.onvif.org/ver20/imaging/wsdl",
    "tt": "http://www.onvif.org/ver10/schema",
}


def creds_from_rtsp(url):
    u = urlparse(url)
    return u.hostname, unquote(u.username or ""), unquote(u.password or "")


class OnvifError(RuntimeError):
    pass


class Onvif:
    def __init__(self, host, user, password, port=8000, timeout=5):
        self.host, self.port, self.user, self.password, self.timeout = host, port, user, password, timeout
        self.device_url = f"http://{host}:{port}/onvif/device_service"

    def _security(self):
        nonce = os.urandom(16)
        created = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + self.password.encode()).digest()).decode()
        return (
            '<Security s:mustUnderstand="1" xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd">'
            f"<UsernameToken><Username>{self.user}</Username>"
            '<Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">'
            f"{digest}</Password>"
            '<Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-soap-message-security-1.0#Base64Binary">'
            f"{base64.b64encode(nonce).decode()}</Nonce>"
            f'<Created xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd">{created}</Created>'
            "</UsernameToken></Security>"
        )

    def call(self, body, url=None, auth=True):
        """Schickt einen SOAP-Body, gibt das <s:Body>-Element zurück."""
        env = (
            f'<?xml version="1.0" encoding="UTF-8"?><s:Envelope xmlns:s="{NS["s"]}">'
            f"<s:Header>{self._security() if auth else ''}</s:Header><s:Body>{body}</s:Body></s:Envelope>"
        )
        req = urllib.request.Request(url or self.device_url, data=env.encode(),
                                     headers={"Content-Type": "application/soap+xml; charset=utf-8"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            data = e.read()
        root = ET.fromstring(data)
        bodyel = root.find("s:Body", NS)
        fault = bodyel.find("s:Fault", NS)
        if fault is not None:
            reason = " ".join(t.strip() for t in fault.itertext() if t.strip())
            raise OnvifError(reason)
        return bodyel

    # --- Device ---
    def device_information(self):
        b = self.call(f'<GetDeviceInformation xmlns="{NS["tds"]}"/>')
        r = b.find("tds:GetDeviceInformationResponse", NS)
        return {re.sub(r"{.*}", "", c.tag): c.text for c in r}

    def services(self):
        b = self.call(f'<GetServices xmlns="{NS["tds"]}"><IncludeCapability>false</IncludeCapability></GetServices>')
        return {s.find("tds:Namespace", NS).text: s.find("tds:XAddr", NS).text
                for s in b.iter(f'{{{NS["tds"]}}}Service')}

    def system_time(self):
        b = self.call(f'<GetSystemDateAndTime xmlns="{NS["tds"]}"/>', auth=False)
        utc = b.find(".//tt:UTCDateTime", NS)
        d, t = utc.find("tt:Date", NS), utc.find("tt:Time", NS)
        g = lambda e, n: int(e.find(f"tt:{n}", NS).text)  # noqa: E731
        dtt = b.find(".//tt:DateTimeType", NS)
        return (datetime.datetime(g(d, "Year"), g(d, "Month"), g(d, "Day"), g(t, "Hour"), g(t, "Minute"), g(t, "Second")),
                dtt.text if dtt is not None else None)

    # --- Media ---
    def profiles(self, media_url):
        b = self.call(f'<GetProfiles xmlns="{NS["trt"]}"/>', url=media_url)
        out = []
        for p in b.iter(f'{{{NS["trt"]}}}Profiles'):
            enc = p.find("tt:VideoEncoderConfiguration", NS)
            vs = p.find("tt:VideoSourceConfiguration", NS)
            info = {"token": p.get("token"), "name": p.findtext("tt:Name", namespaces=NS),
                    "ptz": p.find("tt:PTZConfiguration", NS) is not None,
                    "source": vs.findtext("tt:SourceToken", namespaces=NS) if vs is not None else None}
            if enc is not None:
                res = enc.find("tt:Resolution", NS)
                info.update(encoding=enc.findtext("tt:Encoding", namespaces=NS),
                            resolution=f'{res.findtext("tt:Width", namespaces=NS)}x{res.findtext("tt:Height", namespaces=NS)}'
                            if res is not None else None,
                            fps=enc.findtext("tt:RateControl/tt:FrameRateLimit", namespaces=NS))
            out.append(info)
        return out

    def stream_uri(self, media_url, token):
        b = self.call(
            f'<GetStreamUri xmlns="{NS["trt"]}"><StreamSetup><Stream xmlns="{NS["tt"]}">RTP-Unicast</Stream>'
            f'<Transport xmlns="{NS["tt"]}"><Protocol>RTSP</Protocol></Transport></StreamSetup>'
            f"<ProfileToken>{token}</ProfileToken></GetStreamUri>", url=media_url)
        return b.findtext(".//tt:Uri", namespaces=NS)

    # --- PTZ ---
    def ptz_nodes(self, ptz_url):
        b = self.call(f'<GetNodes xmlns="{NS["tptz"]}"/>', url=ptz_url)
        nodes = []
        for n in b.iter(f'{{{NS["tptz"]}}}PTZNode'):
            spaces = n.find("tt:SupportedPTZSpaces", NS)
            nodes.append({"token": n.get("token"), "name": n.findtext("tt:Name", namespaces=NS),
                          "spaces": sorted({re.sub(r"{.*}", "", c.tag) for c in spaces}) if spaces is not None else [],
                          "max_presets": n.findtext("tt:MaximumNumberOfPresets", namespaces=NS),
                          "home": n.findtext("tt:HomeSupported", namespaces=NS)})
        return nodes

    def ptz_presets(self, ptz_url, token):
        b = self.call(f'<GetPresets xmlns="{NS["tptz"]}"><ProfileToken>{token}</ProfileToken></GetPresets>', url=ptz_url)
        return [(p.get("token"), p.findtext("tt:Name", namespaces=NS)) for p in b.iter(f'{{{NS["tptz"]}}}Preset')]

    def continuous_move(self, ptz_url, token, pan=0.0, tilt=0.0, zoom=0.0):
        """Bewegt mit Geschwindigkeit -1..1, bis stop() kommt."""
        vel = ""
        if pan or tilt:
            vel += f'<PanTilt xmlns="{NS["tt"]}" x="{pan}" y="{tilt}"/>'
        if zoom:
            vel += f'<Zoom xmlns="{NS["tt"]}" x="{zoom}"/>'
        self.call(f'<ContinuousMove xmlns="{NS["tptz"]}"><ProfileToken>{token}</ProfileToken>'
                  f"<Velocity>{vel}</Velocity></ContinuousMove>", url=ptz_url)

    def stop(self, ptz_url, token):
        self.call(f'<Stop xmlns="{NS["tptz"]}"><ProfileToken>{token}</ProfileToken>'
                  "<PanTilt>true</PanTilt><Zoom>true</Zoom></Stop>", url=ptz_url)

    # --- Imaging ---
    def imaging_settings(self, imaging_url, source_token):
        b = self.call(f'<GetImagingSettings xmlns="{NS["timg"]}"><VideoSourceToken>{source_token}</VideoSourceToken>'
                      "</GetImagingSettings>", url=imaging_url)
        s = b.find(".//timg:ImagingSettings", NS)
        return {re.sub(r"{.*}", "", c.tag): (c.text or "").strip() or "…" for c in s} if s is not None else {}
