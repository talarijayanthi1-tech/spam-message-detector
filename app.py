import os
import secrets
import sqlite3

from flask import (Flask, abort, flash, g, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from model import train

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["DATABASE"] = os.path.join(BASE, "app.db")
model = train()


def db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    conn = g.pop("db", None)
    if conn:
        conn.close()


def init_db():
    with app.app_context():
        db().executescript("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
            message TEXT NOT NULL, result TEXT NOT NULL, confidence REAL NOT NULL,
            created TEXT DEFAULT (datetime('now','localtime')));
        """)


@app.before_request
def csrf_protect():
    session.setdefault("csrf", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("csrf") != session["csrf"]:
        abort(400)


@app.route("/", methods=["GET", "POST"])
def home():
    if "user_id" not in session:
        return redirect(url_for("login"))
    result, message = None, ""
    if request.method == "POST":
        message = request.form.get("message", "").strip()[:1000]
        if message:
            probs = model.predict_proba([message])[0]
            best = probs.argmax()
            label = "Spam" if model.classes_[best] == "spam" else "Not Spam"
            result = {"label": label, "confidence": round(float(probs[best]) * 100, 1)}
            db().execute(
                "INSERT INTO history(user_id,message,result,confidence) VALUES(?,?,?,?)",
                (session["user_id"], message, label, result["confidence"]))
            db().commit()
        else:
            flash("Please enter a message.")
    rows = db().execute(
        "SELECT * FROM history WHERE user_id=? ORDER BY id DESC LIMIT 20",
        (session["user_id"],)).fetchall()
    return render_template("index.html", result=result, message=message, rows=rows)


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if not name or len(password) < 6:
            flash("Enter a username and a password of 6+ characters.")
        else:
            try:
                db().execute("INSERT INTO users(username,password) VALUES(?,?)",
                             (name, generate_password_hash(password)))
                db().commit()
                flash("Account created. Please log in.")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That username is taken.")
    return render_template("auth.html", title="Register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = db().execute("SELECT * FROM users WHERE username=?",
                            (request.form.get("username", "").strip(),)).fetchone()
        if user and check_password_hash(user["password"], request.form.get("password", "")):
            session.clear()
            session["user_id"], session["username"] = user["id"], user["username"]
            return redirect(url_for("home"))
        flash("Wrong username or password.")
    return render_template("auth.html", title="Login")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


init_db()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
