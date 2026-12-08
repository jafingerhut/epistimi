#! /bin/bash

grep -i warn "$1"  | egrep -v 'Token not allowed in a PDF string' | egrep -v 'destination with the same identifier.*{(figure|equation)' | egrep -v 'Package everypage Warning: ' | egrep -v 'Package: infwarerr '
exit 0
