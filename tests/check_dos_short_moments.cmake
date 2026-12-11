if(NOT DEFINED DOS_KPM OR NOT DEFINED OUT)
  message(FATAL_ERROR "check_dos_short_moments requires DOS_KPM and OUT")
endif()

file(REMOVE "${OUT}")
execute_process(
  COMMAND "${DOS_KPM}" --L=4 --n-cheb=2 --R=4 --grid=32 "--out=${OUT}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr
)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "dos_kpm failed (${result}): ${stderr}")
endif()
if(NOT stdout MATCHES "mu_0\\.\\.2 =")
  message(FATAL_ERROR "short-moment output is missing mu_0..2: ${stdout}")
endif()
if(stdout MATCHES "mu_0\\.\\.3")
  message(FATAL_ERROR "short-moment output regressed to mu_0..3: ${stdout}")
endif()
if(NOT EXISTS "${OUT}")
  message(FATAL_ERROR "dos_kpm did not create the requested CSV: ${OUT}")
endif()
file(READ "${OUT}" csv LIMIT 128)
if(NOT csv MATCHES "^E,rho\n")
  message(FATAL_ERROR "requested CSV has the wrong header: ${csv}")
endif()
message(STATUS "dos_kpm --out and mu_0..2 regression passed")
