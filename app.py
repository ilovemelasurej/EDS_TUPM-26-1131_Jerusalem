import json
import os
from pathlib import Path

import pandas as pd
from flask import Flask, abort, flash, redirect, render_template, request, send_from_directory, url_for
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from flask_wtf.csrf import CSRFProtect

from analysis.env02_pipeline import ENV02PipelineError, run_env02_pipeline
from forms import LoginForm, LogoutForm, RegisterForm, RunPipelineForm
from models import User, db

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
RESULTS_JSON = OUTPUTS_DIR / "tables" / "env02_pipeline_results.json"
CLEANED_CSV = BASE_DIR / "data" / "env02_west_africa_cleaned.csv"

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-in-production-env02")
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get(
    "DATABASE_URL", f"sqlite:///{(BASE_DIR / 'instance' / 'env02_app.db').as_posix()}"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

(BASE_DIR / "instance").mkdir(parents=True, exist_ok=True)

db.init_app(app)
csrf = CSRFProtect(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please sign in to access the ENV-02 Research Dashboard."


@login_manager.user_loader
def load_user(user_id: str):
    return db.session.get(User, int(user_id))


def _load_or_run_results(force_run: bool = False):
    if force_run or not RESULTS_JSON.exists():
        return run_env02_pipeline(project_root=BASE_DIR)
    try:
        with RESULTS_JSON.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return run_env02_pipeline(project_root=BASE_DIR)


def _load_cleaned_preview(limit: int = 12):
    if not CLEANED_CSV.exists():
        return []
    try:
        df = pd.read_csv(CLEANED_CSV)
        cols = [
            c
            for c in ["date", "city_clean", "aod_550", "rh_pct", "humidity_group", "outlier_flag_label"]
            if c in df.columns
        ]
        preview_df = df[cols].head(limit).copy()
        if "aod_550" in preview_df.columns:
            preview_df["aod_550"] = preview_df["aod_550"].map(lambda v: f"{float(v):.4f}")
        if "rh_pct" in preview_df.columns:
            preview_df["rh_pct"] = preview_df["rh_pct"].map(lambda v: f"{float(v):.2f}%")
        return preview_df.to_dict(orient="records")
    except Exception:
        return []


@app.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = LoginForm()
    if form.validate_on_submit():
        username_clean = form.username.data.strip()
        user = User.query.filter_by(username=username_clean).first()
        if user and user.check_password(form.password.data):
            login_user(user)
            flash(f"Welcome back, {user.username}.", "success")
            next_page = request.args.get("next")
            if next_page and next_page.startswith("/"):
                return redirect(next_page)
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "danger")

    return render_template("login.html", form=form)


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = RegisterForm()
    if form.validate_on_submit():
        username_clean = form.username.data.strip()
        email_clean = form.email.data.strip().lower()
        existing = User.query.filter(
            (User.username == username_clean) | (User.email == email_clean)
        ).first()
        if existing:
            flash("An account with that username or email already exists.", "warning")
            return render_template("register.html", form=form)

        new_user = User(username=username_clean, email=email_clean)
        new_user.set_password(form.password.data)
        db.session.add(new_user)
        db.session.commit()
        flash("Account created. You may now sign in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html", form=form)


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_form = LogoutForm()
    if logout_form.validate_on_submit():
        signed_out_user = current_user.username
        logout_user()
        return render_template("logout.html", signed_out_user=signed_out_user)
    flash("Invalid logout request.", "danger")
    return redirect(url_for("dashboard"))


@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    run_form = RunPipelineForm()
    logout_form = LogoutForm()
    force_refresh = False

    if run_form.validate_on_submit():
        force_refresh = True

    try:
        report = _load_or_run_results(force_run=force_refresh)
        if force_refresh:
            flash(f"ENV-02 pipeline refreshed in {report.get('execution_time_ms', 0)} ms.", "success")
    except ENV02PipelineError as exc:
        flash(str(exc), "danger")
        report = None

    preview_rows = _load_cleaned_preview(limit=12)

    return render_template(
        "dashboard.html",
        report=report,
        preview_rows=preview_rows,
        run_form=run_form,
        logout_form=logout_form,
    )


@app.route("/outputs/static/<path:filename>")
@login_required
def serve_static_output(filename: str):
    static_root = (OUTPUTS_DIR / "static").resolve()
    target = (static_root / filename).resolve()
    if not str(target).startswith(str(static_root)) or not target.exists():
        abort(404)
    return send_from_directory(static_root, filename)


@app.route("/outputs/animations/<path:filename>")
@login_required
def serve_animation_output(filename: str):
    anim_root = (OUTPUTS_DIR / "animations").resolve()
    target = (anim_root / filename).resolve()
    if not str(target).startswith(str(anim_root)) or not target.exists():
        abort(404)
    return send_from_directory(anim_root, filename)


with app.app_context():
    db.create_all()


if __name__ == "__main__":
    app.run(debug=True)