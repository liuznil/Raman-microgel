@echo off
set "LATEX=pdflatex -interaction=nonstopmode -halt-on-error"

echo ============================================
echo   Compiling manuscript, supplementary information, and cover letter
echo ============================================

echo [1/6] Manuscript: first pass...
%LATEX% microgel_raman_saa.tex
if errorlevel 1 goto :error

echo [2/6] Manuscript: second pass...
%LATEX% microgel_raman_saa.tex
if errorlevel 1 goto :error

echo [3/6] Supplementary information: first pass...
%LATEX% supplementary_information.tex
if errorlevel 1 goto :error

echo [4/6] Supplementary information: second pass...
%LATEX% supplementary_information.tex
if errorlevel 1 goto :error

echo [5/6] Cover letter: first pass...
%LATEX% cover_letter.tex
if errorlevel 1 goto :error

echo [6/6] Cover letter: second pass...
%LATEX% cover_letter.tex
if errorlevel 1 goto :error

echo ============================================
echo   Done!
echo   Outputs: microgel_raman_saa.pdf, supplementary_information.pdf,
echo   and cover_letter.pdf
echo ============================================
exit /b 0

:error
echo ============================================
echo   Build failed.
echo ============================================
exit /b 1