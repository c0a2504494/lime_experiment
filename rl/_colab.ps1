param(
  [Parameter(Mandatory=$true)][string]$Session,
  [Parameter(Mandatory=$true)][string]$CodeFile,
  [int]$TimeoutSec = 120
)
# Direct MCP-over-HTTP caller for Colab (bypasses broken MCP client).
# Usage: _colab.ps1 -Session runtimes/r-.../sessions/s-... -CodeFile payload.py
$oauthPath = "$env:APPDATA\devin\mcp\oauth\f0ebc51063be8558.json"
$oj = Get-Content $oauthPath -Raw | ConvertFrom-Json
$now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
if ($oj.expires_at -lt $now + 60) {
  $mc = Get-Content "$env:APPDATA\devin\mcp_config.json" -Raw | ConvertFrom-Json
  $cid = $mc.mcpServers.'colab-cloud'.oauthClientId
  $csec = $mc.mcpServers.'colab-cloud'.oauthClientSecret
  $body = @{ client_id=$cid; client_secret=$csec; refresh_token=$oj.refresh_token; grant_type='refresh_token' }
  $resp = Invoke-RestMethod -Uri 'https://oauth2.googleapis.com/token' -Method Post -Body $body
  $oj.access_token = $resp.access_token
  $oj.expires_at = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + $resp.expires_in - 60
  $oj | ConvertTo-Json -Depth 5 | Set-Content $oauthPath -Encoding UTF8
}
$code = Get-Content $CodeFile -Raw -Encoding UTF8
$rpc = @{ jsonrpc='2.0'; id=1; method='tools/call'; params=@{ name='execute_code'; arguments=@{ session=$Session; code=$code } } } | ConvertTo-Json -Depth 8
$rpcFile = "$env:TEMP\colab_rpc.json"
$outFile = "$env:TEMP\colab_out.txt"
[System.IO.File]::WriteAllText($rpcFile, $rpc, (New-Object System.Text.UTF8Encoding($false)))
# SSE stream never closes; use curl --max-time and parse partial output
& curl.exe -s --max-time $TimeoutSec -X POST 'https://colaboratory.googleapis.com/mcp' -H "Authorization: Bearer $($oj.access_token)" -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' --data-binary "@$rpcFile" -o $outFile 2>$null
$text = Get-Content $outFile -Raw -Encoding UTF8
# Parse SSE: find data: lines, decode jsonrpc, extract structured content
$out = ''
foreach ($line in ($text -split "`n")) {
  if ($line.StartsWith('data: ')) {
    $js = $line.Substring(6) | ConvertFrom-Json
    if ($js.result.structuredContent) {
      $sc = $js.result.structuredContent
      if ($sc.stdout) { $out += $sc.stdout }
      if ($sc.stderr) { $out += "`n[stderr] " + $sc.stderr }
      if ($sc.executionError) { $out += "`n[error] " + ($sc.executionError | ConvertTo-Json -Compress -Depth 4) }
    } elseif ($js.result.content) {
      foreach ($c in $js.result.content) {
        if ($c.type -eq 'text') {
          try { $inner = $c.text | ConvertFrom-Json; if ($inner.stdout) { $out += $inner.stdout }; if ($inner.executionError) { $out += "`n[error] " + ($inner.executionError | ConvertTo-Json -Compress -Depth 4) } }
          catch { $out += $c.text }
        }
      }
    } elseif ($js.error) {
      $out += "`n[rpc-error] " + ($js.error | ConvertTo-Json -Compress)
    }
  }
}
if (-not $out) { Write-Output $text.Substring(0, [Math]::Min(1500, $text.Length)) } else { Write-Output $out }
