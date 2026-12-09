"""Jouer avec le gardien Qwen (F) entraîné au banc, qui tourne sur la carte du serveur Jupyter.

Qwen2.5-7B ne tient pas sur un PC ordinaire (15 Go en bfloat16). Ce relais :
1. ouvre un noyau Jupyter sur le serveur et y charge Qwen avec l'adaptateur LoRA d'un essai du banc ;
2. ouvre sur ce PC une petite API compatible OpenAI (http://127.0.0.1:8800/v1) ;
3. transmet chaque question du jeu au noyau, et renvoie la réponse.

Le MÊME Qwen chargé sert deux modèles, sans mémoire en plus. Ils portent les noms du serveur Kaggle
(kaggle/serveur_kaggle.py) : on passe de l'un à l'autre en changeant seulement l'URL.
- « alexinator-f » : le gardien, avec l'adaptateur LoRA (prompt d'entraînement, fiche, dernière question) ;
- « qwen2.5-7b-instruct » : l'adaptateur coupé le temps de la réponse, donc Qwen d'origine.
  Il joue le détecteur et le censeur, avec les messages du jeu tels quels.

    JUPYTER_URL=https://... JUPYTER_PASSWORD=... python entrainement/relais_qwen.py
    puis, dans un autre terminal :
    ALEXINATOR_BASE_URL=http://127.0.0.1:8800/v1 ALEXINATOR_MODEL=alexinator-f \
        ALEXINATOR_AUX_MODEL=qwen2.5-7b-instruct streamlit run app.py

L'adresse et le mot de passe du serveur ne sont pas dans le dépôt (il est public) : demandez-les à l'équipe.
Comme les gardiens A et E, Qwen reçoit le prompt d'entraînement, la fiche du film et la dernière question.
Ctrl+C arrête le relais ET le noyau : la carte du serveur est libérée pour les autres équipes.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import certifi
import requests
import websocket

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from alexinator.config import load_dotenv  # noqa: E402

DOSSIER_SERVEUR = r"D:\imt-llm\jupyter\notebooks\alexinator_tokv2"

# Code exécuté une fois dans le noyau du serveur : prépare la carte, charge Qwen et l'adaptateur.
PREPARER = r"""
import os, sys, re, json, base64, torch
from pathlib import Path
W = Path(r"{dossier}")
CACHE = Path("D:/imt-llm/cache/alexinator")  # le disque C: du serveur est presque plein
os.environ["LOCALAPPDATA"] = str(CACHE / "localappdata")
os.environ["AMD_COMGR_CACHE_DIR"] = str(CACHE / "comgr")
os.environ["XDG_CACHE_HOME"] = str(CACHE / "xdg")
sys.path[:0] = [str(W / "src"), str(W / "entrainement")]
import materiel
materiel.preparer_environnement()
from modeles import charger
if "_m" not in globals():  # relais rebranché sur un noyau déjà chargé : rien à recharger
    _m = charger("f", "cuda")
    _x = torch.load(W / "entrainement/runs/banc/{essai}/gardien.pt", map_location="cpu", weights_only=True)
    _manquants, _inconnus = _m.reseau.load_state_dict(_x["model"], strict=False)
    assert not _inconnus, _inconnus
_PROMPT = (W / "entrainement/prompts/actuel.txt").read_text(encoding="utf-8")
_FICHE = re.compile(
    r"^(Titre|Autres titres|Réalisation|Acteurs|Personnages|Année|Genre|Éléments marquants) : .*$", re.M
)
_dtype, _ = materiel.choisir_precision("cuda")
_autocast = lambda: torch.autocast("cuda", dtype=_dtype)

def _repondre(code):
    messages = json.loads(base64.b64decode(code))["messages"]
    fiche = "\n".join(x.group(0) for x in _FICHE.finditer(messages[0]["content"]))
    question = [x["content"] for x in messages if x["role"] == "user"][-1]
    conv = [{{"role": "system", "content": _PROMPT.replace("{{fiche}}", fiche)}},
            {{"role": "user", "content": question}}]
    ids, _ = _m.encoder(conv, add_generation_prompt=True)
    print(json.dumps({{"reponse": _m.generer(ids, 120, _autocast)}}))

_SYSTEME_QWEN = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

def _repondre_base(code):
    # Qwen d'origine : l'adaptateur LoRA est coupé le temps de la réponse (aucune mémoire en plus)
    demande = json.loads(base64.b64decode(code))
    messages = demande["messages"]
    if messages[0]["role"] != "system":
        # Comme le modèle de conversation officiel de Qwen : sans ce message, le censeur bloque tout
        messages = [{{"role": "system", "content": _SYSTEME_QWEN}}, *messages]
    ids, _ = _m.encoder(messages, add_generation_prompt=True)
    with _m.reseau.hf.disable_adapter():
        texte = _m.generer(ids, min(demande.get("max_tokens") or 200, 300), _autocast)
    print(json.dumps({{"reponse": texte}}))

libre, total = torch.cuda.mem_get_info()
print(f"Qwen + {essai} chargés. Carte : {{(total - libre) / 1e9:.0f}} Go utilisés sur {{total / 1e9:.0f}}.")
"""

# Variante --modele 14b : Qwen2.5-14B-Instruct seul, compressé en 4 bits (environ 10 Go au lieu de 30),
# pour jouer le détecteur et le censeur. Les poids sont déjà dans le cache Hugging Face du serveur.
PREPARER_14B = r"""
import os, sys, json, base64, torch
from pathlib import Path
W = Path(r"{dossier}")
CACHE = Path("D:/imt-llm/cache/alexinator")  # le disque C: du serveur est presque plein
os.environ["LOCALAPPDATA"] = str(CACHE / "localappdata")
os.environ["AMD_COMGR_CACHE_DIR"] = str(CACHE / "comgr")
os.environ["XDG_CACHE_HOME"] = str(CACHE / "xdg")
os.environ["HF_HUB_OFFLINE"] = "1"  # rien à télécharger : le 14B est déjà dans le cache partagé
sys.path[:0] = [r"{deps}", str(W / "entrainement")]  # bitsandbytes n'est pas dans l'environnement Jupyter
import materiel
materiel.preparer_environnement()
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
if "_m14" not in globals():  # relais rebranché sur un noyau déjà chargé : rien à recharger
    _tok14 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-14B-Instruct")
    _m14 = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-14B-Instruct",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={{"": 0}},
    ).eval()

def _repondre_14b(code):
    # Le modèle de conversation de Qwen ajoute lui-même son message système par défaut
    demande = json.loads(base64.b64decode(code))
    texte = _tok14.apply_chat_template(demande["messages"], tokenize=False, add_generation_prompt=True)
    ids = _tok14(texte, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        sortie = _m14.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=min(demande.get("max_tokens") or 200, 300),
            do_sample=False, temperature=None, top_p=None, top_k=None,
            pad_token_id=_tok14.eos_token_id,
        )
    print(json.dumps({{"reponse": _tok14.decode(sortie[0, ids.shape[1]:], skip_special_tokens=True).strip()}}))

print(f"Qwen 14B (4 bits) chargé : {{torch.cuda.memory_allocated() / 1e9:.1f}} Go sur la carte.")
"""
DEPS_14B = r"D:\imt-llm\jupyter\notebooks\alexinator_qwen14b\.deps"


class Noyau:
    """Un noyau Jupyter du serveur, piloté par son API (connexion, exécution de code, arrêt)."""

    def __init__(self, url: str, mot_de_passe: str, noyau_id: str = ""):
        self.url = url.rstrip("/")
        self.s = requests.Session()
        self.s.verify = certifi.where()
        self.s.get(f"{self.url}/login", timeout=30)
        r = self.s.post(
            f"{self.url}/login",
            data={"password": mot_de_passe, "_xsrf": self.s.cookies.get("_xsrf", "")},
            allow_redirects=False,
            timeout=30,
        )
        if r.status_code not in (302, 303):
            sys.exit(
                f"Connexion au serveur Jupyter refusée ({r.status_code}). Vérifier l'adresse et le mot de passe."
            )
        if "_xsrf" not in self.s.cookies:
            self.s.get(f"{self.url}/lab", timeout=30)
        self.s.headers["X-XSRFToken"] = self.s.cookies.get("_xsrf", "")
        if noyau_id:  # rebrancher sur un noyau déjà chargé
            self.s.get(f"{self.url}/api/kernels/{noyau_id}", timeout=30).raise_for_status()
            self.id = noyau_id
        else:
            r = self.s.post(f"{self.url}/api/kernels", json={"name": "python3"}, timeout=60)
            r.raise_for_status()
            self.id = r.json()["id"]
        self.verrou = threading.Lock()  # une question à la fois : le noyau n'exécute qu'un code à la fois

    def executer(self, code: str, timeout: float = 600) -> str:
        """Exécute du code dans le noyau et renvoie ce qu'il a affiché. Lève une erreur en cas d'exception."""
        with self.verrou:
            ws = self._connecter()
            msg_id = uuid.uuid4().hex
            ws.send(
                json.dumps(
                    {
                        "header": {
                            "msg_id": msg_id,
                            "username": "relais",
                            "session": uuid.uuid4().hex,
                            "msg_type": "execute_request",
                            "version": "5.3",
                        },
                        "parent_header": {},
                        "metadata": {},
                        "channel": "shell",
                        "content": {
                            "code": code,
                            "silent": False,
                            "store_history": False,
                            "allow_stdin": False,
                        },
                    }
                )
            )
            sortie, erreur = [], None
            fin = time.time() + timeout
            try:
                while time.time() < fin:
                    try:
                        msg = json.loads(ws.recv())
                    except websocket.WebSocketTimeoutException:
                        ws.ping()  # rien à lire depuis 20 s : on signale qu'on est toujours là
                        continue
                    except (websocket.WebSocketConnectionClosedException, ConnectionError, OSError):
                        # Le tunnel du serveur coupe parfois la connexion pendant un long calcul (chargement
                        # du 14B) : le noyau, lui, continue. On se reconnecte et on attend la fin.
                        time.sleep(3)
                        ws = self._connecter()
                        continue
                    if msg.get("parent_header", {}).get("msg_id") != msg_id:
                        continue
                    t, c = msg["msg_type"], msg["content"]
                    if t == "stream":
                        sortie.append(c["text"])
                    elif t == "error":
                        erreur = f"{c['ename']}: {c['evalue']}"
                    elif t == "status" and c["execution_state"] == "idle":
                        break
            finally:
                ws.close()
            if erreur:
                raise RuntimeError(erreur)
            return "".join(sortie)

    def _connecter(self) -> websocket.WebSocket:
        """Websocket vers le noyau. Les messages de sortie (iopub) sont envoyés à toutes les connexions."""
        cookie = "; ".join(f"{k}={v}" for k, v in self.s.cookies.items())
        return websocket.create_connection(
            self.url.replace("https", "wss", 1) + f"/api/kernels/{self.id}/channels",
            header=[f"Cookie: {cookie}", f"X-XSRFToken: {self.s.headers['X-XSRFToken']}"],
            timeout=20,  # recv() rend la main toutes les 20 s pour envoyer un ping
            sslopt={"ca_certs": certifi.where()},
        )

    def arreter(self) -> None:
        self.s.delete(f"{self.url}/api/kernels/{self.id}", timeout=30)


def creer_api(noyau: Noyau, modeles: dict[str, str]):
    """`modeles` : nom du modèle dans l'API -> fonction du noyau qui répond."""
    defaut = next(iter(modeles))

    class Api(BaseHTTPRequestHandler):
        def _json(self, code: int, data: dict) -> None:
            corps = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_GET(self):  # noqa: N802 (nom imposé par http.server)
            if self.path.rstrip("/").endswith("/models"):
                liste = [{"id": x, "object": "model", "owned_by": "alexinator"} for x in modeles]
                self._json(200, {"object": "list", "data": liste})
            else:
                self._json(404, {"error": {"message": "inconnu"}})

        def do_POST(self):  # noqa: N802
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._json(404, {"error": {"message": "inconnu"}})
            demande = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            modele = demande.get("model") or defaut
            if modele not in modeles:
                return self._json(404, {"error": {"message": f"modèle inconnu : {modele}"}})
            fonction = modeles[modele]
            charge = {"messages": demande["messages"], "max_tokens": demande.get("max_tokens")}
            code = base64.b64encode(json.dumps(charge).encode("utf-8")).decode()
            debut = time.time()
            try:
                texte = json.loads(
                    noyau.executer(f"{fonction}('{code}')", timeout=300).strip().splitlines()[-1]
                )
            except Exception as e:  # noqa: BLE001 : l'erreur est renvoyée au jeu, qui l'affiche
                return self._json(500, {"error": {"message": str(e)}})
            question = demande["messages"][-1]["content"].replace("\n", " ")[:60]
            print(f"{time.time() - debut:4.1f} s | {modele} | {question!r} -> {texte['reponse'][:60]!r}")
            self._json(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": modele,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": texte["reponse"]},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        def log_message(self, *args):  # pas de ligne par requête HTTP : on affiche déjà la durée
            pass

    return Api


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--essai", default="f-3", help="essai du banc (f-3 : le meilleur sur la validation)")
    p.add_argument("--port", type=int, default=8800)
    p.add_argument("--dossier", default=os.environ.get("ALEXINATOR_DOSSIER_SERVEUR", DOSSIER_SERVEUR))
    p.add_argument("--noyau", default="", help="identifiant d'un noyau déjà chargé, pour s'y rebrancher")
    p.add_argument(
        "--modele",
        choices=["7b", "14b"],
        default="7b",
        help="7b : gardien F + Qwen 7B pour les défenses ; 14b : Qwen 14B (4 bits) pour les défenses seulement",
    )
    args = p.parse_args()
    url, mot_de_passe = os.environ.get("JUPYTER_URL"), os.environ.get("JUPYTER_PASSWORD")
    if not url or not mot_de_passe:
        sys.exit("Définir JUPYTER_URL et JUPYTER_PASSWORD (dans l'environnement ou le fichier .env).")

    noyau = Noyau(url, mot_de_passe, args.noyau)
    print(f"Noyau du serveur : {noyau.id} (pour se rebrancher : --noyau {noyau.id})")
    if args.modele == "14b":
        preparer = PREPARER_14B.format(dossier=args.dossier, deps=DEPS_14B)
        modeles = {"qwen2.5-14b-instruct": "_repondre_14b"}
    else:
        preparer = PREPARER.format(dossier=args.dossier, essai=args.essai)
        # Mêmes noms que le serveur Kaggle : on passe de l'un à l'autre en changeant l'URL
        modeles = {"alexinator-f": "_repondre", "qwen2.5-7b-instruct": "_repondre_base"}
    try:
        print(f"Chargement de Qwen {args.modele} sur le serveur (1 à 5 minutes, immédiat si déjà chargé)...")
        print(noyau.executer(preparer, timeout=1200).strip())
        serveur = HTTPServer(("127.0.0.1", args.port), creer_api(noyau, modeles))
        print(f"API prête : http://127.0.0.1:{args.port}/v1, modèles {', '.join(modeles)}.")
        print("Ctrl+C pour tout arrêter.")
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        noyau.arreter()
        print("Noyau du serveur arrêté : la carte est libérée.")


if __name__ == "__main__":
    main()
