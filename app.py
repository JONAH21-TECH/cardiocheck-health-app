"""Local runner: python app.py  then open http://127.0.0.1:5000"""
from api.index import app

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
