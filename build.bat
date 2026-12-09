@echo off
pushd "%~dp0"
if errorlevel 1 exit /b 1
set "LATEX=pdflatex -interaction=nonstopmode -halt-on-error"
if not exist ".miktex-userdata" mkdir ".miktex-userdata"
if not exist ".miktex-userconfig" mkdir ".miktex-userconfig"
if not exist ".miktex-userinstall" mkdir ".miktex-userinstall"
set "MIKTEX_USERDATA=%CD%\.miktex-userdata"
set "MIKTEX_USERCONFIG=%CD%\.miktex-userconfig"
set "MIKTEX_USERINSTALL=%CD%\.miktex-userinstall"

echo ============================================
echo   Compiling Analytical Chemistry manuscript submission
echo ============================================

%LATEX% microgel_AnalyticalChemistry.tex
if errorlevel 1 goto :error
%LATEX% microgel_AnalyticalChemistry.tex
if errorlevel 1 goto :error
%LATEX% supplementary_information.tex
if errorlevel 1 goto :error
%LATEX% supplementary_information.tex
if errorlevel 1 goto :error
%LATEX% cover_letter_AnalyticalChemistry.tex
if errorlevel 1 goto :error
%LATEX% cover_letter_AnalyticalChemistry.tex
if errorlevel 1 goto :error

echo ============================================
echo   Done!
echo   Outputs: microgel_AnalyticalChemistry.pdf, supplementary_information.pdf,
echo   and cover_letter_AnalyticalChemistry.pdf
echo ============================================
popd
exit /b 0

:error
echo ============================================
echo   Build failed.
echo ============================================
popd
exit /b 1
