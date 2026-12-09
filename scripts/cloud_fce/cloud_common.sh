#!/usr/bin/env bash

cloud_cores() {
    LC_ALL=C lscpu --online --parse=Core,Socket | awk -F, '
        !/^#/ && $1 != "" && $2 != "" && !seen[$0]++ { cores++ }
        END { print (cores > 0 ? cores : 1) }
    '
}
