"""Console weather agent: Open-Meteo -> Groq -> Gmail, on a precise schedule.

Setup:  pip install requests tzdata
        copy .env.example to .env (same folder) and fill it in
Run:    python weather_agent.py             (menu)
        python weather_agent.py --schedule  (start the scheduler directly)
"""
import html, json, logging, os, re, smtplib, ssl, sys, time
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

# ---------------- SETTINGS (edit these) ----------------
LATITUDE, LONGITUDE = 11.0168, 76.9558   # replace with your exact spot
PLACE_NAME = "Coimbatore"                # label shown in the mail
TIMEZONE = "Asia/Kolkata"
SEND_TIMES = ["06:30", "17:30"]          # 24h HH:MM
LOOKAHEAD_HOURS = 12
PREPARE_SECONDS = 90                     # fetch and write this long before send time
LATE_GRACE_MINUTES = 10                  # skip a slot if missed by more than this
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
# -------------------------------------------------------

BASE = Path(__file__).resolve().parent
TZ = ZoneInfo(TIMEZONE)
GROQ = "https://api.groq.com/openai/v1"
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(BASE / "agent.log", encoding="utf-8")])
log = logging.getLogger("agent")

WMO = {0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog",
       48: "Rime fog", 51: "Light drizzle", 53: "Drizzle", 55: "Dense drizzle",
       56: "Freezing drizzle", 57: "Freezing drizzle", 61: "Light rain", 63: "Rain",
       65: "Heavy rain", 66: "Freezing rain", 67: "Freezing rain", 71: "Light snow",
       73: "Snow", 75: "Heavy snow", 77: "Snow grains", 80: "Light showers",
       81: "Showers", 82: "Violent showers", 85: "Snow showers", 86: "Snow showers",
       95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail"}


def load_env():
    path = BASE / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Add it to the .env file.")
    return value


def request_json(method, url, tries=3, **kwargs):
    for attempt in range(1, tries + 1):
        try:
            response = requests.request(method, url, timeout=20, **kwargs)
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
            return response.json()
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            if attempt == tries:
                raise RuntimeError(str(exc)) from exc
            time.sleep(2 * attempt)


# ---------------- weather ----------------
def fetch_weather(when):
    params = {
        "latitude": LATITUDE, "longitude": LONGITUDE, "timezone": TIMEZONE,
        "forecast_days": 3,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                   "precipitation,weather_code,wind_speed_10m,wind_gusts_10m",
        "hourly": "temperature_2m,apparent_temperature,precipitation_probability,"
                  "precipitation,weather_code,wind_speed_10m,wind_gusts_10m,visibility,uv_index",
        "daily": "temperature_2m_max,temperature_2m_min,sunrise,sunset",
    }
    raw = request_json("GET", "https://api.open-meteo.com/v1/forecast", params=params)
    hourly = raw["hourly"]
    start = when.strftime("%Y-%m-%dT%H:00")
    first = next(i for i, t in enumerate(hourly["time"]) if t >= start)
    rows = [{key: values[i] for key, values in hourly.items()}
            for i in range(first, min(first + LOOKAHEAD_HOURS, len(hourly["time"])))]
    day = raw["daily"]["time"].index(when.strftime("%Y-%m-%d"))
    return {"current": raw["current"], "hours": rows,
            "day": {key: values[day] for key, values in raw["daily"].items()},
            "grid": (raw["latitude"], raw["longitude"], raw.get("elevation"))}


def decide(weather):
    """Fixed thresholds, so the model can never contradict the numbers."""
    hours = weather["hours"]

    def peak(key):
        return max((h[key] for h in hours if h[key] is not None), default=0)

    rain_mm = sum(h["precipitation"] or 0 for h in hours)
    chance, gust, uv = peak("precipitation_probability"), peak("wind_gusts_10m"), peak("uv_index")
    heat = peak("apparent_temperature")
    visibility = min((h["visibility"] for h in hours if h["visibility"] is not None), default=10000)
    storm = any(h["weather_code"] >= 95 for h in hours)

    if chance >= 40 or rain_mm >= 1:
        umbrella = "Carry it"
    elif uv >= 8:
        umbrella = "Useful for sun"
    elif chance >= 20:
        umbrella = "Optional"
    else:
        umbrella = "Not needed"

    if storm or rain_mm >= 2.5 or chance >= 60 or gust >= 45 or visibility < 1000:
        vehicle = "Take the car"
    elif chance >= 30 or heat >= 38:
        vehicle = "Bike with care"
    else:
        vehicle = "Bike is fine"

    return {"Umbrella": umbrella, "Vehicle": vehicle,
            "Highest rain chance": f"{chance:.0f}%", "Expected rain": f"{rain_mm:.1f} mm",
            "Peak feels-like": f"{heat:.0f} °C", "Peak wind gust": f"{gust:.0f} km/h",
            "Peak UV index": f"{uv:.1f}"}


# ---------------- LLM ----------------
def groq_headers():
    return {"Authorization": f"Bearer {env('GROQ_API_KEY')}"}


def live_models():
    data = request_json("GET", f"{GROQ}/models", headers=groq_headers())
    return [m["id"] for m in data["data"] if m.get("active", True)]


def chat(model, prompt, tries=2):
    body = {"model": model, "temperature": 0.3, "max_completion_tokens": 2000,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}]}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    elif model.startswith("qwen/"):
        body["reasoning_format"] = "hidden"
    data = request_json("POST", f"{GROQ}/chat/completions", tries=tries,
                        headers=groq_headers(), json=body)
    return json.loads(data["choices"][0]["message"]["content"])


def clean(text):
    """Remove emojis and pictographs from model output."""
    return re.sub("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", str(text)).strip()


def advise(weather, verdict):
    prompt = (
        "You are a travel-day assistant. Use only the data below. Do not change the umbrella "
        "or vehicle verdicts. No emojis. Reply as JSON with keys: "
        '"summary" (max 2 sentences), "tips" (3 to 5 objects with "topic" and "advice", '
        "each advice under 20 words; cover timing, clothing and road safety).\n"
        f"Place: {PLACE_NAME}\nVerdicts: {json.dumps(verdict)}\n"
        f"Hourly: {json.dumps(weather['hours'])}"
    )
    try:
        available = live_models()
    except RuntimeError as exc:
        log.warning("Could not list Groq models: %s", exc)
        available = MODELS
    for model in [m for m in MODELS if m in available]:
        try:
            reply = chat(model, prompt)
            tips = [(clean(t["topic"]), clean(t["advice"])) for t in reply["tips"]]
            return {"summary": clean(reply["summary"]), "tips": tips, "model": model}
        except Exception as exc:  # any bad reply moves on to the next model
            log.warning("%s failed: %s", model, exc)
    return {"summary": "Automated advice is unavailable. The verdicts below come from fixed rules.",
            "tips": [("General", "Check the hourly table before you leave.")], "model": "rules only"}


def check_models():
    skip = ("whisper", "orpheus", "guard")
    for model in live_models():
        if any(word in model for word in skip):
            continue
        try:
            chat(model, 'Reply with the JSON {"ok": true}', tries=1)
            print(f"  WORKING  {model}")
        except Exception as exc:
            print(f"  FAILED   {model}  ({str(exc)[:80]})")


# ---------------- mail ----------------
def table(title, rows, header=None):
    cell = "border:1px solid #d9dde2;padding:7px 10px;text-align:left;font-size:13px;"
    out = [f'<h3 style="font-size:14px;color:#3f4a56;margin:20px 0 6px">{html.escape(title)}</h3>',
           '<table style="border-collapse:collapse;width:100%">']
    if header:
        out.append("<tr>" + "".join(
            f'<th style="{cell}background:#eef0f3">{html.escape(h)}</th>' for h in header) + "</tr>")
    for row in rows:
        out.append("<tr>" + "".join(
            f'<td style="{cell}">{html.escape(str(v))}</td>' for v in row) + "</tr>")
    return "".join(out) + "</table>"


def build_report(when):
    weather = fetch_weather(when)
    verdict = decide(weather)
    advice = advise(weather, verdict)
    now, day = weather["current"], weather["day"]
    lat, lon, height = weather["grid"]

    sections = [
        ("Today's decisions", list(verdict.items()), None),
        (f"Conditions as of {now['time'][11:16]}", [
            ("Sky", WMO.get(now["weather_code"], "Unknown")),
            ("Temperature", f"{now['temperature_2m']} °C (feels {now['apparent_temperature']} °C)"),
            ("Humidity", f"{now['relative_humidity_2m']}%"),
            ("Wind", f"{now['wind_speed_10m']} km/h, gusts {now['wind_gusts_10m']} km/h"),
            ("Day range", f"{day['temperature_2m_min']} to {day['temperature_2m_max']} °C"),
            ("Sunrise / Sunset", f"{day['sunrise'][11:]} / {day['sunset'][11:]}")], None),
        ("Travel guidance", advice["tips"], ("Topic", "Advice")),
        ("Hourly outlook", [
            (h["time"][11:], WMO.get(h["weather_code"], "Unknown"),
             f"{h['temperature_2m']:.0f} °C",
             f"{h['precipitation_probability'] or 0}%", f"{h['precipitation']} mm",
             f"{h['wind_speed_10m']:.0f} km/h") for h in weather["hours"]],
         ("Time", "Sky", "Temp", "Rain chance", "Rain", "Wind")),
    ]
    title = f"Weather and travel brief: {PLACE_NAME}, {when:%d %b %Y}"
    note = (f"Coordinates {LATITUDE}, {LONGITUDE} (model grid {lat:.4f}, {lon:.4f}, "
            f"{height} m). Data: Open-Meteo. Advice: {advice['model']}.")
    body = (f'<div style="font-family:Arial,sans-serif;color:#333;max-width:640px">'
            f'<h2 style="font-size:18px;color:#3f4a56">{html.escape(title)}</h2>'
            f'<p style="font-size:14px">{html.escape(advice["summary"])}</p>'
            + "".join(table(*s) for s in sections)
            + f'<p style="font-size:11px;color:#777;margin-top:18px">{html.escape(note)}</p></div>')
    text = "\n".join([title, "", advice["summary"]] + [
        f"\n{name}\n" + "\n".join("  " + " | ".join(map(str, r)) for r in rows)
        for name, rows, _ in sections] + ["", note])
    return {"subject": title, "html": body, "text": text}


def smtp_login():
    server = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20,
                              context=ssl.create_default_context())
    server.login(env("GMAIL_ADDRESS"), env("GMAIL_APP_PASSWORD").replace(" ", ""))
    return server


def send(report, server=None):
    message = EmailMessage()
    message["Subject"] = report["subject"]
    message["From"] = env("GMAIL_ADDRESS")
    message["To"] = env("RECEIVER_EMAIL")
    message.set_content(report["text"])
    message.add_alternative(report["html"], subtype="html")
    try:
        if server is None:
            raise smtplib.SMTPServerDisconnected
        server.send_message(message)
    except (smtplib.SMTPServerDisconnected, OSError):
        server = smtp_login()
        server.send_message(message)
    finally:
        if server:
            server.close()
    log.info("Mail sent to %s", message["To"])


# ---------------- scheduler ----------------
def parse_times(values):
    return sorted(datetime.strptime(v.strip(), "%H:%M").time() for v in values)


def next_slot(after):
    slots = [datetime.combine(after.date() + timedelta(days=d), t, TZ)
             for d in (0, 1) for t in parse_times(SEND_TIMES)]
    return min(s for s in slots if s > after)


def wait_until(target, show=False):
    """Short sleeps against the wall clock, so there is no drift."""
    while (left := (target - datetime.now(TZ)).total_seconds()) > 0:
        if show:
            print(f"\r  Time remaining: {timedelta(seconds=int(left))}   ", end="", flush=True)
        time.sleep(min(left, 0.5))
    if show:
        print()


def run_slot(slot):
    deadline = slot + timedelta(minutes=LATE_GRACE_MINUTES)
    report = None
    while report is None and datetime.now(TZ) <= deadline:
        try:
            report = build_report(slot)
        except Exception as exc:
            log.error("Preparation failed, retrying in 30 s: %s", exc)
            time.sleep(30)
    if report is None:
        log.error("Gave up on the %s slot.", slot.strftime("%H:%M"))
        return
    wait_until(slot - timedelta(seconds=10))
    server = None
    try:
        server = smtp_login()       # log in early so the send itself is immediate
    except Exception as exc:
        log.warning("Early login failed: %s", exc)
    wait_until(slot)
    if datetime.now(TZ) > deadline:
        log.warning("Missed the slot (was the computer asleep?). Skipping.")
        return
    for attempt in range(3):
        try:
            send(report, server)
            return
        except Exception as exc:
            log.error("Send attempt %d failed: %s", attempt + 1, exc)
            server = None
            time.sleep(10)


def scheduler():
    for name in ("GROQ_API_KEY", "GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "RECEIVER_EMAIL"):
        env(name)
    last = datetime.now(TZ)
    print("Scheduler running. Press Ctrl+C to return to the menu.")
    while True:
        slot = next_slot(max(last, datetime.now(TZ)))
        log.info("Next mail at %s", slot.strftime("%d %b %H:%M:%S %Z"))
        wait_until(slot - timedelta(seconds=PREPARE_SECONDS), show=True)
        run_slot(slot)
        last = slot


# ---------------- console ----------------
MENU = """
==================== WEATHER AGENT ====================
  Location : {place} ({lat}, {lon})
  Schedule : {times} ({tz})
-------------------------------------------------------
  1  Show weather and advice now
  2  Save email preview (preview.html)
  3  Send email now
  4  Start scheduler
  5  Change send times
  6  Check which Groq models work
  7  Test Gmail login
  0  Exit
"""


def menu():
    global SEND_TIMES
    while True:
        print(MENU.format(place=PLACE_NAME, lat=LATITUDE, lon=LONGITUDE,
                          times=", ".join(SEND_TIMES), tz=TIMEZONE))
        try:
            choice = input("Select: ").strip()
            if choice == "1":
                print(build_report(datetime.now(TZ))["text"])
            elif choice == "2":
                path = BASE / "preview.html"
                path.write_text('<meta charset="utf-8">' + build_report(datetime.now(TZ))["html"],
                                encoding="utf-8")
                print(f"Saved {path}")
            elif choice == "3":
                send(build_report(datetime.now(TZ)))
            elif choice == "4":
                scheduler()
            elif choice == "5":
                values = input("Times as HH:MM, comma separated: ").split(",")
                SEND_TIMES = [t.strftime("%H:%M") for t in parse_times(values)]
                print("Updated for this session. Edit SEND_TIMES in the code to keep it.")
            elif choice == "6":
                check_models()
            elif choice == "7":
                smtp_login().quit()
                print("Gmail login successful.")
            elif choice == "0":
                return
            else:
                print("Choose a number from the menu.")
        except KeyboardInterrupt:
            print("\nStopped. Choose 0 to exit.")
        except EOFError:
            return
        except Exception as exc:
            log.error("%s", exc)


if __name__ == "__main__":
    load_env()
    send_at = os.environ.get("SEND_AT", "").strip()
    if send_at:
        SEND_TIMES = [t.strftime("%H:%M") for t in parse_times([send_at])]
    if "--send-now" in sys.argv:
        try:
            send(build_report(datetime.now(TZ)))
        except Exception as exc:
            log.error("Immediate send failed: %s", exc)
            raise
    if "--schedule" in sys.argv:
        try:
            scheduler()
        except KeyboardInterrupt:
            print("\nScheduler stopped.")
    else:
        menu()
