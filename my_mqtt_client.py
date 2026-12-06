"""
my_mqtt_client.py
Small Flask-style helper for MQTT (needs paho-mqtt 2.x).

SENDING
    import my_mqtt_client as app
    app.configure(hostname="localhost", port=1883, topic="mjcf/update")
    app.send_json({"a": 1})                    # uses the topic from configure
    app.send_json({"a": 1}, "other/topic")     # uses this topic just this once

RECEIVING (like @app.route in Flask)
    @app.topic("mjcf/update")
    def on_update(data):                       # data is a dict if JSON, else text
        print(data)

    @app.topic("sensors/+/temp")               # + matches one level, # matches the rest
    def on_temp(data, topic):                  # ask for 'topic' as 2nd argument if needed
        print(topic, data)

    app.run()                                  # blocks and keeps listening
"""

import json
import inspect
import traceback

import paho.mqtt.client as mqtt
import paho.mqtt.publish as publish

# ---------------------------------------------------------------- settings
_settings = {
    "hostname": "localhost",
    "port": 1883,
    "topic": None,
}


def configure(hostname=None, port=None, topic=None):
    """Set broker address, port and default topic. Only the values you give are changed."""
    if hostname is not None:
        _settings["hostname"] = hostname
    if port is not None:
        _settings["port"] = port
    if topic is not None:
        _settings["topic"] = topic


# ---------------------------------------------------------------- sending
def send(payload, topic=None):
    """Send text. If topic is not given, the topic from configure() is used."""
    topic = topic or _settings["topic"]
    if topic is None:
        raise ValueError("No topic given. Pass topic=... or call configure(topic=...) first.")
    publish.single(
        topic,
        payload,
        hostname=_settings["hostname"],
        port=_settings["port"],
    )


def send_json(data, topic=None):
    """Turn a Python dictionary into JSON text and send it."""
    send(json.dumps(data), topic)


# ---------------------------------------------------------------- receiving
_handlers = {}    # topic filter -> function
_client = None    # created the first time it is needed


def _on_connect(client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        print("my_mqtt_client: connection failed:", reason_code)
        return
    # Subscribing here means we also re-subscribe automatically after a reconnect
    for topic_filter in _handlers:
        client.subscribe(topic_filter)
    print("my_mqtt_client: listening on", list(_handlers))


def _make_callback(func):
    wants_topic = len(inspect.signature(func).parameters) >= 2

    def callback(client, userdata, msg):
        text = msg.payload.decode("utf-8", errors="replace")
        try:
            data = json.loads(text)
        except ValueError:
            data = text
        try:
            if wants_topic:
                func(data, msg.topic)
            else:
                func(data)
        except Exception:
            # One broken handler must not stop the others
            traceback.print_exc()

    return callback


def _get_client():
    global _client
    if _client is None:
        _client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        _client.on_connect = _on_connect
    return _client


def topic(topic_filter):
    """Decorator: run the function whenever a message arrives on this topic."""
    def decorator(func):
        _handlers[topic_filter] = func
        _get_client().message_callback_add(topic_filter, _make_callback(func))
        return func
    return decorator


def run(block=True):
    """Connect and start listening. block=True keeps your program running."""
    client = _get_client()
    client.connect(_settings["hostname"], _settings["port"])
    if block:
        client.loop_forever()
    else:
        client.loop_start()