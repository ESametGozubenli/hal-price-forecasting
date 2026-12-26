param(
    [string]$WorkingDirectory = (Join-Path $PSScriptRoot 'external_fx_work')
)

$root = (Resolve-Path -LiteralPath $WorkingDirectory).Path
New-Item -ItemType Directory -Force -Path "$root/bulletins","$root/http_status" | Out-Null
Get-Content -LiteralPath "$root/requested_dates.txt" | ForEach-Object -Parallel {
    $root = $using:root
    $date = $_
    $file = Join-Path "$root/bulletins" "$date.xml"
    if (Test-Path -LiteralPath $file) { return }
    $statusFile = Join-Path "$root/http_status" "$date.txt"
    $day = [datetime]::ParseExact($date, 'yyyy-MM-dd', [cultureinfo]::InvariantCulture)
    $uri = 'https://www.tcmb.gov.tr/kurlar/{0:yyyyMM}/{0:ddMMyyyy}.xml' -f $day
    try {
        $response = Invoke-WebRequest -Uri $uri -TimeoutSec 15 -SkipHttpErrorCheck -ErrorAction Stop
        if ($response.StatusCode -eq 200) {
            [xml]$xml = $response.Content
            $quotes = $xml.SelectNodes('/Tarih_Date/Currency[@CurrencyCode="USD" or @CurrencyCode="EUR"]')
            if ($quotes.Count -ne 2) { throw 'Invalid TCMB XML payload' }
            [IO.File]::WriteAllText($file, $response.Content)
        } else {
            [IO.File]::WriteAllText($statusFile, "HTTP $($response.StatusCode)")
        }
    } catch {
        [IO.File]::WriteAllText($statusFile, "Transport: $($_.Exception.Message)")
    }
} -ThrottleLimit 8
