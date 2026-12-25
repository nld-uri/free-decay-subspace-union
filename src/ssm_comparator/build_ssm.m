function build_ssm(tag, modes, order, style, reltol)
%BUILD_SSM  Export an SSM reduced model of the 40-mass chain computed by the released SSMTool 2.6.
%   Chain: unit masses, K = tridiag(-1,2.0176,-1), Rayleigh damping (engine.model), spring at mass 29
%   (0.4 x^2 + 1.0 x^3), force A cos(Omega t) at mass 21. SSMTool form: M x'' + C x' + K x + fnl(x) = eps*fext.
%   The stored forcing is for A = 1; the leading-order nonautonomous part is linear in A.
%   modes: master mode numbers (each contributes a complex-conjugate pair); order: expansion order.
here = fileparts(mfilename('fullpath')); root = fullfile(here,'..','..','output','ssm_comparator');
N = 40; K = 2.0176*eye(N) - diag(ones(N-1,1),1) - diag(ones(N-1,1),-1); w = sqrt(sort(eig(K)));
al = .02*w(1)*w(3)/(w(1)+w(3)); be = .02/(w(1)+w(3)); C = al*eye(N) + be*K; M = eye(N);
Om = 0.31404767321325877;                       % protocol.json
f2 = sptensor([29 29 29], 0.4, [N N N]); f3 = sptensor([29 29 29 29], 1.0, [N N N N]);
DS = DynamicalSystem(2); set(DS,'M',sparse(M),'C',sparse(C),'K',sparse(K),'fnl',{f2,f3});
set(DS.Options,'Emax',N,'Nmax',100,'notation','multiindex');
b = zeros(N,1); b(21) = 1; DS.add_forcing([b b]/2, [-1;1], 1); DS.Omega = Om;
DS.linear_spectral_analysis();
S = SSM(DS); set(S.Options,'notation','multiindex','paramStyle',style,'reltol',reltol);
master = reshape([2*modes-1; 2*modes],1,[]);
if numel(master) <= 12
    S.choose_E(master);                          % released routine, includes the outer-resonance listing
else
    % choose_E lists all outer resonances to order 10; with 24 master coordinates that is 9.2e7 rows.
    % The listing only prints a warning. The master subspace is set exactly as choose_E sets it.
    S.E.spectrum = DS.spectrum.Lambda(master); S.E.basis = DS.spectrum.V(:,master);
    S.E.adjointBasis = DS.spectrum.W(:,master); S.resonance.outer.occurs = false;
end
t = tic; [W0,R0] = S.compute_whisker(order); [W1,R1] = S.compute_perturbed_whisker(0,W0,R0,Om); tb = toc(t);
out.lam = S.E.spectrum; out.V = full(S.E.basis); out.Wadj = full(S.E.adjointBasis); out.B = full(DS.B); out.Om = Om;
out.order = order; out.modes = modes; out.style = style; out.reltol = reltol; out.build_s = tb;
for k = 1:order
    out.(sprintf('W0c%d',k)) = full(W0(k).coeffs); out.(sprintf('W0i%d',k)) = full(W0(k).ind);
    out.(sprintf('R0c%d',k)) = full(R0(k).coeffs); out.(sprintf('R0i%d',k)) = full(R0(k).ind);
end
for i = 1:2
    out.(sprintf('kappa%d',i)) = W1(i).kappa; out.(sprintf('W1c%d',i)) = full(W1(i).W(1).coeffs);
    out.(sprintf('R1c%d',i)) = full(R1(i).R(1).coeffs);
end
if ~isfolder(fullfile(root,'models')), mkdir(fullfile(root,'models')); end
save(fullfile(root,'models',[tag '.mat']),'-struct','out','-v7');
fprintf('%s: %d master coordinates, order %d, %s, reltol %g, build %.1f s\n',tag,numel(master),order,style,reltol,tb);
end
