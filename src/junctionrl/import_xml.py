"""Parse a bounded, self-contained SUMO XML source without resolving references."""

import re
from xml.etree import ElementTree as ET

from .import_bundle import MAX_SOURCE_BYTES


class _LocalTree(ET.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise ValueError("Remove the DOCTYPE and entities. Use a self-contained XML export.")

    def pi(self, target, text):
        raise ValueError("Remove XML processing instructions from the SUMO export.")


def parse_xml(text, root_name):
    """Return a checked tree. Leave original text untouched for hashing and execution."""
    try:
        if not isinstance(text, str) or not text or len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ValueError(f"Choose nonempty UTF-8 XML of at most {MAX_SOURCE_BYTES:,} bytes.")
        declaration = re.match(r"^\ufeff?<\?xml\s+(.*?)\?>", text, re.S)
        if declaration:
            encoding = re.search(r"""encoding\s*=\s*["']([^"']+)""", declaration[1])
            if encoding and encoding[1].upper() != "UTF-8":
                raise ValueError("Re-export with UTF-8 encoding.")
        if "\x00" in text:
            raise ValueError("Remove NUL characters and re-export as UTF-8.")
        parser = ET.XMLParser(target=_LocalTree())
        root = ET.fromstring(text, parser=parser)
        if root.tag != root_name:
            raise ValueError(f"Expected a <{root_name}> document.")
        # NetEdit writes a schema hint. SUMO validation is disabled at runtime.
        schema = "net_file.xsd" if root_name == "net" else "routes_file.xsd"
        for scheme in ("http", "https"):
            key = "{" + scheme + "://www.w3.org/2001/XMLSchema-instance}noNamespaceSchemaLocation"
            hint = root.attrib.pop(key, None)
            if hint is not None and hint not in {f"{s}://sumo.dlr.de/xsd/{schema}" for s in ("http", "https")}:
                raise ValueError("Remove the external XML schema reference.")
        for node in root.iter():
            projection = node.get("projParameter", "")
            if re.search(r"(?:[/\\]|(?:init|grids|file|catalog|model|path)\s*=)", projection, re.I):
                raise ValueError("Remove external projection files and export local coordinates in NetEdit.")
            if node.tag.startswith("{") or node.tag in {"include", "xi:include"}:
                raise ValueError("Remove includes and namespaced elements. Supply one standalone XML file.")
            if any(key.startswith("{") or key.lower() in {"href", "file", "src", "imgfile", "osgfile"}
                   for key in node.attrib):
                raise ValueError(f"Remove external references from <{node.tag}>.")
        return root
    except (ValueError, ET.ParseError) as exc:
        label = ".net.xml" if root_name == "net" else ".rou.xml"
        raise ValueError(f"{label}: {exc}") from exc
