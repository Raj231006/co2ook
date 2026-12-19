import json, sys, urllib.request

base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860").rstrip("/")
def call(path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

print(call("/health"))
print(call("/ingredients?q=beef&limit=5"))
out = call("/predict", {"ingredients": ["ground beef", "onion", "garlic", "tomato", "kidney bean", "chili powder"]})
print(json.dumps(out, indent=2))
