from flask import Flask, render_template, request

app = Flask(__name__)
SUBJECTS = ["NIS", "MAN", "EIT", "SFT"]


@app.route("/", methods=["GET", "POST"])
def dashboard():
    name = request.form.get("student_name")
    return render_template("index.html", subjects=SUBJECTS, name=name)


if __name__ == "__main__":
    app.run(debug=True)