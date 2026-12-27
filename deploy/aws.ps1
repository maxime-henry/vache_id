<#
.SYNOPSIS
Runs Vache ID on an AWS EC2 server that is switched on only when needed.

.DESCRIPTION
setup      Once: creates the SSH key, firewall, fixed IP and server, then deploys the app.
start      Switches the server on and waits until the app answers.
stop       Switches the server off (then only its disk and fixed IP are billed).
status     Server state and address.
deploy     Sends the current code and deploy/.env, then rebuilds and restarts the app.
wake       Creates or updates the wake page: a web page with a password that starts the server (AWS Lambda).
push-data  Replaces the server's library with data/library from this PC.
pull-data  Replaces data/library on this PC with the server's library (the old one is kept as a backup).
logs       Last lines of the app and Caddy logs.
ssh        Opens a shell on the server.
remove     Deletes the server, its disk, fixed IP, firewall and SSH key (run pull-data first).

The server also switches itself off after 30 minutes without a signed-in request (deploy/autostop.sh).
Settings live in deploy/.env (created by the first run, never committed).

.EXAMPLE
.\deploy\aws.ps1 start
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('setup', 'start', 'stop', 'status', 'deploy', 'wake', 'push-data', 'pull-data', 'logs', 'ssh', 'remove')]
    [string]$Command,
    # Skip the confirmation of push-data, pull-data and remove.
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$Root = Split-Path $PSScriptRoot -Parent
$EnvFile = Join-Path $PSScriptRoot '.env'
$Key = Join-Path $env:USERPROFILE '.ssh\vache-id.pem'
$KnownHosts = Join-Path $env:USERPROFILE '.ssh\vache-id_known_hosts'
$Tar = Join-Path $env:SystemRoot 'System32\tar.exe'
$Name = 'vache-id'
$Remote = '/opt/vache_id'

function New-Password {
    $alphabet = 'abcdefghjkmnpqrstuvwxyz23456789'.ToCharArray()
    $bytes = New-Object byte[] 15
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $chars = $bytes | ForEach-Object { $alphabet[$_ % $alphabet.Length] }
    (0..2 | ForEach-Object { -join $chars[($_ * 5)..($_ * 5 + 4)] }) -join '-'
}

function Read-Settings {
    if (-not (Test-Path $EnvFile)) {
        $lines = @(
            '# Vache ID server settings, used by deploy/aws.ps1 and copied to the server. Never commit this file.',
            'AWS_REGION=eu-west-3',
            'INSTANCE_TYPE=t4g.small',
            "VACHE_ID_PASSWORD=$(New-Password)",
            '# Set by setup from the fixed IP.',
            'VACHE_ID_DOMAIN='
        )
        [IO.File]::WriteAllLines($EnvFile, $lines)
        Write-Host "Created $EnvFile with a new password."
    }
    $settings = @{}
    foreach ($line in Get-Content $EnvFile) {
        if ($line -match '^\s*([A-Z_]+)\s*=\s*(.*?)\s*$') { $settings[$Matches[1]] = $Matches[2] }
    }
    foreach ($name in 'AWS_REGION', 'INSTANCE_TYPE', 'VACHE_ID_PASSWORD') {
        if (-not $settings[$name]) { throw "Fill $name in $EnvFile." }
    }
    $settings
}

function Set-Setting([string]$Name, [string]$Value) {
    $lines = @(Get-Content $EnvFile | Where-Object { $_ -notmatch "^\s*$Name\s*=" }) + "$Name=$Value"
    [IO.File]::WriteAllLines($EnvFile, [string[]]$lines)
    $Settings[$Name] = $Value
    if ($Name -eq 'VACHE_ID_DOMAIN') { $script:Url = "https://$Value" }
}

$Settings = Read-Settings
$Region = $Settings.AWS_REGION
$Url = "https://$($Settings.VACHE_ID_DOMAIN)"

function Invoke-Aws {
    $output = & aws @args --region $Region --output text
    if ($LASTEXITCODE) { throw "aws $($args -join ' ') failed." }
    $text = ($output -join "`n").Trim()
    if ($text -eq 'None') { '' } else { $text }
}

function Get-InstanceId {
    Invoke-Aws ec2 describe-instances --filters "Name=tag:Name,Values=$Name" `
        'Name=instance-state-name,Values=pending,running,stopping,stopped' `
        --query 'Reservations[].Instances[].InstanceId'
}

function Get-Instance {
    $id = Get-InstanceId
    if (-not $id) { throw "No '$Name' server in $Region. Run: .\deploy\aws.ps1 setup" }
    $state, $ip = (Invoke-Aws ec2 describe-instances --instance-ids $id `
            --query 'Reservations[0].Instances[0].[State.Name,PublicIpAddress]') -split '\s+'
    [pscustomobject]@{ Id = $id; State = $state; Ip = $(if ($ip -and $ip -ne 'None') { $ip }) }
}

function Get-SecurityGroupId {
    Invoke-Aws ec2 describe-security-groups --filters "Name=group-name,Values=$Name" --query 'SecurityGroups[0].GroupId'
}

function Invoke-Ssh([string]$Ip, [string]$RemoteCommand) {
    & ssh -i $Key -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$KnownHosts" -o HostKeyAlias=$Name `
        -o ConnectTimeout=10 -o LogLevel=ERROR "ubuntu@$Ip" $RemoteCommand
    if ($LASTEXITCODE) { throw "Command failed on the server: $RemoteCommand" }
}

function Send-File([string]$Ip, [string]$Path, [string]$Target) {
    & scp -q -i $Key -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$KnownHosts" -o HostKeyAlias=$Name `
        -o LogLevel=ERROR $Path "ubuntu@${Ip}:$Target"
    if ($LASTEXITCODE) { throw "Upload of $Path failed." }
}

function Receive-File([string]$Ip, [string]$Source, [string]$Path) {
    & scp -q -i $Key -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$KnownHosts" -o HostKeyAlias=$Name `
        -o LogLevel=ERROR "ubuntu@${Ip}:$Source" $Path
    if ($LASTEXITCODE) { throw "Download of $Source failed." }
}

function Wait-Ssh([string]$Ip) {
    $ErrorActionPreference = 'Continue'
    for ($try = 0; $try -lt 30; $try++) {
        & ssh -i $Key -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$KnownHosts" -o HostKeyAlias=$Name `
            -o ConnectTimeout=5 -o LogLevel=ERROR "ubuntu@$Ip" true 2>$null
        if (-not $LASTEXITCODE) { return }
        Start-Sleep 5
    }
    throw "The server does not answer on SSH ($Ip)."
}

function Get-RunningInstance {
    $instance = Get-Instance
    if ($instance.State -ne 'running') { throw "The server is $($instance.State). Run: .\deploy\aws.ps1 start" }
    $instance
}

function Confirm-Action([string]$Message) {
    if ($Force) { return }
    if ((Read-Host "$Message Type yes to continue") -ne 'yes') { throw 'Cancelled.' }
}

function Wait-App {
    Write-Host "Waiting for $Url ..."
    for ($try = 0; $try -lt 60; $try++) {
        try {
            if ((Invoke-WebRequest "$Url/login" -UseBasicParsing -TimeoutSec 10).StatusCode -eq 200) {
                Write-Host "Vache ID is up: $Url"
                return
            }
        } catch { }
        Start-Sleep 10
    }
    Write-Warning "No answer from $Url yet: the first start builds the app and gets the certificate. Check with: .\deploy\aws.ps1 logs"
}

function New-Server {
    if (Get-InstanceId) { Write-Host 'The server already exists.'; return }

    if (-not (Test-Path $Key)) {
        if (Invoke-Aws ec2 describe-key-pairs --filters "Name=key-name,Values=$Name" --query 'KeyPairs[0].KeyName') {
            throw "AWS has a '$Name' key pair but $Key is missing. Delete it: aws ec2 delete-key-pair --key-name $Name --region $Region"
        }
        New-Item -ItemType Directory -Force (Split-Path $Key) | Out-Null
        $material = Invoke-Aws ec2 create-key-pair --key-name $Name --key-type ed25519 --query KeyMaterial
        [IO.File]::WriteAllText($Key, ($material -replace "`r", '') + "`n")
        & icacls $Key /inheritance:r /grant:r "$($env:USERNAME):R" | Out-Null
    }

    $group = Get-SecurityGroupId
    if (-not $group) {
        $vpc = Invoke-Aws ec2 describe-vpcs --filters 'Name=is-default,Values=true' --query 'Vpcs[0].VpcId'
        if (-not $vpc) { throw "No default VPC in ${Region}: create one in the VPC console (Actions > Create default VPC)." }
        $group = Invoke-Aws ec2 create-security-group --group-name $Name --description 'Vache ID web and SSH' `
            --vpc-id $vpc --query GroupId
        # SSH is open to every address (office networks send it from changing IPs) but accepts only the key.
        foreach ($port in 22, 80, 443) {
            Invoke-Aws ec2 authorize-security-group-ingress --group-id $group --protocol tcp --port $port --cidr 0.0.0.0/0 | Out-Null
        }
    }

    $arch = if ($Settings.INSTANCE_TYPE -match '^[a-z]+\d+[a-z]*g[a-z]*\.') { 'arm64' } else { 'amd64' }
    $image = Invoke-Aws ssm get-parameter --query Parameter.Value `
        --name "/aws/service/canonical/ubuntu/server/24.04/stable/current/$arch/hvm/ebs-gp3/ami-id"
    $boot = @(
        '#!/bin/bash',
        'set -e',
        'fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile',
        "echo '/swapfile none swap sw 0 0' >> /etc/fstab",
        'apt-get update',
        'DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io docker-compose-v2',
        'systemctl enable --now docker',
        "mkdir -p $Remote/data/library && chown -R ubuntu:ubuntu $Remote"
    ) -join "`n"
    $bootFile = Join-Path $env:TEMP 'vache-id-boot.sh'
    [IO.File]::WriteAllText($bootFile, $boot + "`n")
    Write-Host "Creating a $($Settings.INSTANCE_TYPE) server in $Region ..."
    $id = Invoke-Aws ec2 run-instances --image-id $image --instance-type $Settings.INSTANCE_TYPE --key-name $Name `
        --security-group-ids $group --user-data "file://$bootFile" --metadata-options HttpTokens=required `
        --instance-initiated-shutdown-behavior stop `
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=16,VolumeType=gp3}' `
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$Name}]" "ResourceType=volume,Tags=[{Key=Name,Value=$Name}]" `
        --query 'Instances[0].InstanceId'
    Remove-Item $bootFile
    Invoke-Aws ec2 wait instance-running --instance-ids $id | Out-Null
    $instance = Get-Instance
    Wait-Ssh $instance.Ip
    Write-Host 'Installing Docker on the server ...'
    Invoke-Ssh $instance.Ip 'cloud-init status --wait > /dev/null; test -x /usr/bin/docker'
}

function Set-FixedAddress {
    # An Elastic IP survives stops, so the sslip.io name (which resolves to the IP written in it) never changes.
    $instance = Get-Instance
    $allocation, $ip = (Invoke-Aws ec2 describe-addresses --filters "Name=tag:Name,Values=$Name" `
            --query 'Addresses[0].[AllocationId,PublicIp]') -split '\s+'
    if (-not $allocation) {
        $allocation, $ip = (Invoke-Aws ec2 allocate-address --domain vpc --query '[AllocationId,PublicIp]' `
                --tag-specifications "ResourceType=elastic-ip,Tags=[{Key=Name,Value=$Name}]") -split '\s+'
    }
    if ($instance.Ip -ne $ip) {
        Invoke-Aws ec2 associate-address --instance-id $instance.Id --allocation-id $allocation | Out-Null
    }
    Set-Setting VACHE_ID_DOMAIN "$($ip -replace '\.', '-').sslip.io"
}

function Publish-Code {
    if (-not $Settings.VACHE_ID_DOMAIN) { throw 'No address yet. Run: .\deploy\aws.ps1 setup' }
    $instance = Get-RunningInstance
    Wait-Ssh $instance.Ip
    $files = git -C $Root ls-files --cached --others --exclude-standard | Where-Object { Test-Path (Join-Path $Root $_) }
    $list = Join-Path $env:TEMP 'vache-id-files.txt'
    $archive = Join-Path $env:TEMP 'vache-id-code.tgz'
    [IO.File]::WriteAllLines($list, [string[]]$files)
    & $Tar -czf $archive -C $Root -T $list
    if ($LASTEXITCODE) { throw 'Packing the code failed.' }
    Write-Host 'Sending the code ...'
    Send-File $instance.Ip $archive '/tmp/vache-id-code.tgz'
    Send-File $instance.Ip $EnvFile "$Remote/.env"
    Remove-Item $list, $archive
    Write-Host 'Building and starting the app (several minutes the first time) ...'
    Invoke-Ssh $instance.Ip ("cd $Remote && chmod 600 .env && rm -rf vache_id deploy && tar -xzf /tmp/vache-id-code.tgz " +
        '&& rm /tmp/vache-id-code.tgz && sudo docker compose up -d --build --remove-orphans && sudo docker image prune -f > /dev/null ' +
        '&& sudo docker compose restart caddy ' +
        "&& echo '*/5 * * * * root sh $Remote/deploy/autostop.sh' | sudo tee /etc/cron.d/vache-id-autostop > /dev/null")
    Wait-App
}

function Publish-Wake {
    # The wake page may only start this one server and read its state.
    # Existence checks below read native exit codes, so their stderr must not stop the script.
    $ErrorActionPreference = 'Continue'
    $instance = Get-Instance
    if (-not $Settings.VACHE_ID_DOMAIN) { throw 'No address yet. Run: .\deploy\aws.ps1 setup' }
    $account = Invoke-Aws sts get-caller-identity --query Account
    $function = "$Name-wake"
    $temp = Join-Path $env:TEMP 'vache-id-wake'
    New-Item -ItemType Directory -Force $temp | Out-Null
    try {
        $trust = '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
        $policy = '{"Version":"2012-10-17","Statement":[' +
            "{`"Effect`":`"Allow`",`"Action`":`"ec2:StartInstances`",`"Resource`":`"arn:aws:ec2:${Region}:${account}:instance/$($instance.Id)`"}," +
            '{"Effect":"Allow","Action":"ec2:DescribeInstances","Resource":"*"},' +
            "{`"Effect`":`"Allow`",`"Action`":[`"logs:CreateLogStream`",`"logs:PutLogEvents`"],`"Resource`":`"arn:aws:logs:${Region}:${account}:log-group:/aws/lambda/${function}:*`"}]}"
        [IO.File]::WriteAllText("$temp\trust.json", $trust)
        [IO.File]::WriteAllText("$temp\policy.json", $policy)
        $role = & aws iam get-role --role-name $function --query Role.Arn --output text 2>$null
        if ($LASTEXITCODE) {
            $role = Invoke-Aws iam create-role --role-name $function --assume-role-policy-document "file://$temp\trust.json" --query Role.Arn
            $fresh = $true
        }
        Invoke-Aws iam put-role-policy --role-name $function --policy-name $function --policy-document "file://$temp\policy.json" | Out-Null

        $log = "/aws/lambda/$function"
        if (-not (Invoke-Aws logs describe-log-groups --log-group-name-prefix $log --query 'logGroups[0].logGroupName')) {
            Invoke-Aws logs create-log-group --log-group-name $log | Out-Null
        }
        Invoke-Aws logs put-retention-policy --log-group-name $log --retention-in-days 7 | Out-Null

        $zip = "$temp\wake.zip"
        Compress-Archive -Force -ErrorAction Stop -Path (Join-Path $PSScriptRoot 'wake\lambda_function.py') -DestinationPath $zip
        $hash = -join ([Security.Cryptography.SHA256]::Create().ComputeHash(
                [Text.Encoding]::UTF8.GetBytes($Settings.VACHE_ID_PASSWORD)) | ForEach-Object { $_.ToString('x2') })
        $environment = "Variables={INSTANCE_ID=$($instance.Id),APP_URL=$Url,PASSWORD_SHA256=$hash}"
        & aws lambda get-function --function-name $function --region $Region --output text --query Configuration.FunctionName 2>$null | Out-Null
        if ($LASTEXITCODE) {
            if ($fresh) { Start-Sleep 10 }  # A new IAM role takes a few seconds to be usable by Lambda.
            Invoke-Aws lambda create-function --function-name $function --runtime python3.13 --architectures arm64 `
                --handler lambda_function.handler --role $role --zip-file "fileb://$zip" --timeout 10 --memory-size 128 `
                --environment $environment | Out-Null
            Invoke-Aws lambda wait function-active-v2 --function-name $function | Out-Null
        } else {
            Invoke-Aws lambda update-function-code --function-name $function --zip-file "fileb://$zip" | Out-Null
            Invoke-Aws lambda wait function-updated-v2 --function-name $function | Out-Null
            Invoke-Aws lambda update-function-configuration --function-name $function --environment $environment | Out-Null
            Invoke-Aws lambda wait function-updated-v2 --function-name $function | Out-Null
        }

        $wake = & aws lambda get-function-url-config --function-name $function --region $Region --query FunctionUrl --output text 2>$null
        if ($LASTEXITCODE) {
            $wake = Invoke-Aws lambda create-function-url-config --function-name $function --auth-type NONE --query FunctionUrl
            Invoke-Aws lambda add-permission --function-name $function --statement-id public-url --principal '*' `
                --action lambda:InvokeFunctionUrl --function-url-auth-type NONE | Out-Null
            Invoke-Aws lambda add-permission --function-name $function --statement-id public-url-invoke --principal '*' `
                --action lambda:InvokeFunction --invoked-via-function-url | Out-Null
        }
        Set-Setting WAKE_URL $wake.Trim().TrimEnd('/')
        Write-Host "Wake page: $($Settings.WAKE_URL)"
    } finally {
        Remove-Item -Recurse -Force $temp
    }
}

switch ($Command) {
    'setup' {
        New-Server
        Set-FixedAddress
        # Before the code: the app links its offline page to the wake page.
        Publish-Wake
        Publish-Code
        Write-Host "Password: $($Settings.VACHE_ID_PASSWORD) (also in $EnvFile)"
        Write-Host 'Send your herd with: .\deploy\aws.ps1 push-data'
    }
    'deploy' { Publish-Code }
    'wake' {
        $before = $Settings.WAKE_URL
        Publish-Wake
        if ($Settings.WAKE_URL -ne $before) { Write-Host 'The wake page moved: run deploy so the app links to it.' }
    }
    'start' {
        $instance = Get-Instance
        if ($instance.State -ne 'running') {
            Invoke-Aws ec2 start-instances --instance-ids $instance.Id | Out-Null
            Invoke-Aws ec2 wait instance-running --instance-ids $instance.Id | Out-Null
        }
        Wait-App
    }
    'stop' {
        $instance = Get-Instance
        Invoke-Aws ec2 stop-instances --instance-ids $instance.Id | Out-Null
        Write-Host 'The server is stopping: only its disk and fixed IP are billed while it is off.'
    }
    'status' {
        $instance = Get-Instance
        Write-Host "Server $($instance.Id) in ${Region}: $($instance.State)"
        if ($instance.Ip) { Write-Host "Address: $Url ($($instance.Ip))" }
    }
    'push-data' {
        $instance = Get-RunningInstance
        Confirm-Action "This replaces the server's herd, photos and models with $Root\data\library."
        $archive = Join-Path $env:TEMP 'vache-id-library.tgz'
        # The phone's model files (library/ondevice) are rebuilt on demand: no need to carry them around.
        & $Tar -czf $archive -C (Join-Path $Root 'data') --exclude 'library/tls' --exclude 'library/ondevice' library
        if ($LASTEXITCODE) { throw 'Packing data\library failed.' }
        Write-Host "Sending $([math]::Round((Get-Item $archive).Length / 1MB)) MB ..."
        Send-File $instance.Ip $archive '/tmp/vache-id-library.tgz'
        Remove-Item $archive
        Invoke-Ssh $instance.Ip ("cd $Remote && sudo docker compose stop app && sudo rm -rf data/library " +
            '&& sudo tar -xzf /tmp/vache-id-library.tgz -C data && rm /tmp/vache-id-library.tgz && sudo docker compose up -d app')
        Write-Host 'Library sent.'
    }
    'pull-data' {
        $instance = Get-RunningInstance
        Confirm-Action "This replaces $Root\data\library with the server's library (the current one is kept as a backup)."
        Invoke-Ssh $instance.Ip ("cd $Remote && sudo docker compose stop app && sudo tar -czf /tmp/vache-id-library.tgz " +
            '--exclude library/ondevice -C data library && sudo chown ubuntu /tmp/vache-id-library.tgz; sudo docker compose start app')
        $archive = Join-Path $env:TEMP 'vache-id-library.tgz'
        Receive-File $instance.Ip '/tmp/vache-id-library.tgz' $archive
        Invoke-Ssh $instance.Ip 'rm /tmp/vache-id-library.tgz'
        $library = Join-Path $Root 'data\library'
        if (Test-Path $library) {
            $backup = "$library.backup-$(Get-Date -Format yyyyMMdd-HHmmss)"
            Move-Item $library $backup
            Write-Host "Previous library kept in $backup"
        }
        & $Tar -xzf $archive -C (Join-Path $Root 'data')
        if ($LASTEXITCODE) { throw 'Unpacking the library failed.' }
        Remove-Item $archive
        Write-Host "Library received in $library"
    }
    'logs' {
        $instance = Get-RunningInstance
        Invoke-Ssh $instance.Ip "cd $Remote && sudo docker compose logs --tail 60"
    }
    'ssh' {
        $instance = Get-RunningInstance
        & ssh -i $Key -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$KnownHosts" -o HostKeyAlias=$Name "ubuntu@$($instance.Ip)"
    }
    'remove' {
        Confirm-Action 'This deletes the server, its disk with the herd on it, its fixed IP and the wake page.'
        $ErrorActionPreference = 'Continue'
        $function = "$Name-wake"
        & aws lambda delete-function --function-name $function --region $Region 2>$null
        & aws iam delete-role-policy --role-name $function --policy-name $function 2>$null
        & aws iam delete-role --role-name $function 2>$null
        & aws logs delete-log-group --log-group-name "/aws/lambda/$function" --region $Region 2>$null
        Set-Setting WAKE_URL ''
        $id = Get-InstanceId
        if ($id) {
            Invoke-Aws ec2 terminate-instances --instance-ids $id | Out-Null
            Invoke-Aws ec2 wait instance-terminated --instance-ids $id | Out-Null
        }
        $group = Get-SecurityGroupId
        if ($group) { Invoke-Aws ec2 delete-security-group --group-id $group | Out-Null }
        $allocation = Invoke-Aws ec2 describe-addresses --filters "Name=tag:Name,Values=$Name" --query 'Addresses[0].AllocationId'
        if ($allocation) { Invoke-Aws ec2 release-address --allocation-id $allocation | Out-Null }
        Set-Setting VACHE_ID_DOMAIN ''
        Invoke-Aws ec2 delete-key-pair --key-name $Name | Out-Null
        if (Test-Path $Key) { Remove-Item $Key -Force }
        if (Test-Path $KnownHosts) { Remove-Item $KnownHosts }
        Write-Host 'Server removed.'
    }
}
