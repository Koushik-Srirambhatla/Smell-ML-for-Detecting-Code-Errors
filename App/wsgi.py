from app import app

# WSGI servers (gunicorn/uwsgi) look for `application` by default.
application = app
