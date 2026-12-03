% Optimal cluster-head probability in LEACH:
% analytical optimum vs simulation (MATLAB)
% Run from this single script: >> ch_opt_sim

clear; clc; close all;

P = struct('N',100,'L',100,'bs',[50 150],'E0',0.5,'Eelec',50e-9,'Efs',10e-12, ...
 'Emp',0.0013e-12,'Eda',5e-9,'K',4000,'CTRL',200);

nRuns = 20; baseSeed = 2026;

% ---------------- 1) analytical optimum ----------------

cEdge = 0.40;

kClosed = sqrt(P.N*P.Efs*(1/3)*P.L^2 / epsBS(P));

ks = 1:0.1:40;
Em = arrayfun(@(k) Estoch(k,cEdge,P), ks);

[~,ix] = min(Em);
kRef = ks(ix);

fprintf('k_opt closed form = %.2f, refined model = %.2f (p = %.3f)\n', kClosed, kRef, kRef/P.N);

% ---------------- 2) energy per round vs p ----------------

pv = 0.01:0.01:0.30;
Esim = zeros(numel(pv),nRuns);

for a = 1:numel(pv)
  for i = 1:nRuns
    m = simulate(pv(a), baseSeed+i-1, false, P);
    Esim(a,i) = m(4);
  end
end

[~,jm] = min(mean(Esim,2));
fprintf('simulated energy-optimal p = %.2f\n', pv(jm));

% ---------------- 3) lifetime vs p ----------------

pl = [0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.10 0.12 0.15 0.20 0.30];

Lf = zeros(numel(pl),nRuns,3);

for a = 1:numel(pl)
  for i = 1:nRuns
    m = simulate(pl(a), baseSeed+i-1, true, P);
    Lf(a,i,:) = m(1:3);
  end
end

disp([pl' squeeze(mean(Lf,2))]);

figure;
plot(pv, mean(Esim,2),'o-');
hold on;
plot(ks/P.N, Em,'r-');
xlabel('p');
ylabel('Energy/round (mJ)');
legend('simulation','model');
grid on;

% --------------------------------------------------------

function e = epsBS(P)
% Mean amplifier cost per bit to the BS

d0 = sqrt(P.Efs/P.Emp);
g = ((1:400)-0.5)/400*P.L;
[X,Y] = meshgrid(g,g);

d = hypot(X-P.bs(1), Y-P.bs(2));

e = mean(mean((d<d0).*P.Efs.*d.^2 + ...
    (d>=d0).*P.Emp.*d.^4));

end

function e = etx(b,d,P)

d0 = sqrt(P.Efs/P.Emp);

e = b*(P.Eelec + (d<d0).*P.Efs.*d.^2 + ...
    (d>=d0).*P.Emp.*d.^4);

end

function e = Emodel(k,c,P)
% mJ per round, k heads, including set-up

N=P.N;
K=P.K;
C=P.CTRL;
Ee=P.Eelec;
L=P.L;
d2=c*L^2/k;
mem=N-k;
eB=epsBS(P);

data = mem*K*(Ee+P.Efs*d2) + mem*K*Ee + ...
    N*K*P.Eda + k*K*(Ee+eB);

ctrl = k*C*(Ee+P.Emp*(sqrt(2)*L)^4) + ...
    mem*k*C*Ee + mem*C*(Ee+P.Efs*d2) + mem*C*Ee ...
    + k*C*(Ee+P.Efs*d2) + mem*C*Ee;

e = 1e3*(data+ctrl);

end

function e = Estoch(kb,c,P)
% Number of heads ~ Poisson(kb); none -> all direct

kk = 1:79;
w = exp(-kb + kk*log(kb) - gammaln(kk+1));

e = sum(w .* arrayfun(@(k) Emodel(k,c,P), kk));

g = ((1:400)-0.5)/400*P.L;
[X,Y] = meshgrid(g,g);
d = hypot(X-P.bs(1),Y-P.bs(2));

e = e + exp(-kb) * 1e3*P.N*mean(mean(etx(P.K,d,P)));

end

function m = simulate(prob, seed, lifetime, P)

N=P.N;
L=P.L;
K=P.K;
C=P.CTRL;
dmax=sqrt(2)*L;

rng(seed);
pos = L*rand(N,2);

cr = RandStream('mt19937ar','Seed',seed+100000);

dBS = hypot(pos(:,1)-P.bs(1), pos(:,2)-P.bs(2));

D = hypot(pos(:,1)-pos(:,1)', pos(:,2)-pos(:,2)');

E = P.E0*ones(N,1);
G = true(N,1);
epoch = max(1,round(1/prob));

FND=0;
HND=0;
LND=0;
rounds=0;
used=0;

nR = 100;
maxR = 10000;

if ~lifetime
    maxR = nR;
end

for r = 0:maxR-1

    alive = E>0;

    if ~any(alive)
        break;
    end

    if mod(r,epoch)==0
        G(:)=true;
    end

    thr = min(1, prob/(1-prob*mod(r,epoch)));

    isCH = alive & G & (rand(cr,N,1) < thr);
    G(isCH)=false;

    dE = zeros(N,1);
    ch = find(isCH);

    if isempty(ch)

        dE(alive) = etx(K,dBS(alive),P);

    else

        mem = find(alive & ~isCH);

        [dmin,ix] = min(D(mem,ch),[],2);
        assign = ch(ix);

        dE(ch) = dE(ch) + etx(C,dmax,P);

        dE(mem) = dE(mem) + P.Eelec*C*numel(ch) + etx(C,dmin,P);

        for c = ch'

            sel = (assign==c);
            mc = mem(sel);
            nm = numel(mc);

            dE(c) = dE(c) + P.Eelec*C*nm;

            if nm>0

                dE(c) = dE(c) + etx(C,max(dmin(sel)),P);

                dE(mc) = dE(mc) + P.Eelec*C;

                dE(mc) = dE(mc) + etx(K,dmin(sel),P);

                dE(c) = dE(c) + P.Eelec*K*nm;

            end

            dE(c) = dE(c) + P.Eda*K*(nm+1) + etx(K,dBS(c),P);

        end

    end

    E = max(E-dE,0);

    nDead = sum(E<=0);
    rounds = r+1;

    if r < nR
        used = used + sum(dE);
    end

    if FND==0 && nDead>=1
        FND=r+1;
    end

    if HND==0 && nDead>=N/2
        HND=r+1;
    end

    if LND==0 && nDead==N
        LND=r+1;
        if lifetime
            break;
        end
    end

end

if FND==0
    FND=rounds;
end

if HND==0
    HND=rounds;
end

if LND==0
    LND=rounds;
end

m = [FND HND LND 1e3*used/min(nR,rounds)];

end



