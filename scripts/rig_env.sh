# Sourced by the capture scripts: export every KEY=value of the rig file
# ($RIG_ENV, else rig.env at the repository root) whose KEY is not already set
# in the environment, so a value the web server or the shell passes wins --
# the rule backend/rig.py applies. Blank lines and # comments are skipped, one
# pair of quotes around a value is stripped. See rig.env.example.
RIG_ENV=${RIG_ENV:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/rig.env}
if [ -r "$RIG_ENV" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line#"${line%%[![:space:]]*}"}
        case $line in '#'*|'') continue ;; *=*) ;; *) continue ;; esac
        key=${line%%=*}; key=${key%"${key##*[![:space:]]}"}
        case $key in ''|[0-9]*|*[!A-Za-z0-9_]*) continue ;; esac
        val=${line#*=}
        val=${val#"${val%%[![:space:]]*}"}; val=${val%"${val##*[![:space:]]}"}
        case $val in \"?*\") val=${val#\"}; val=${val%\"} ;; \'?*\') val=${val#\'}; val=${val%\'} ;; esac
        [ -n "${!key+x}" ] || export "$key=$val"
    done <"$RIG_ENV"
fi
unset line key val
