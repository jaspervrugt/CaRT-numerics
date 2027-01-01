function test_matrix_matlab_ar(fixture_dir,result_dir,days)
    % Accuracy-only regression of the independent MATLAB matrix RK2-AR.
    %
    % INPUT ARGUMENTS:
    % fixture_dir : Directory of common binary model-input fixtures.
    % result_dir : Directory of saved reference and regression outputs.
    % days : Number of daily forcing rows to simulate (30 for smoke test).
    %
    % OUTPUT ARGUMENTS:
    % None. Writes Q and Q+J outputs for cross-language comparison.

    files = dir(fullfile(fixture_dir,'*.input'));
    for i = 1:numel(files)
        path = fullfile(files(i).folder,files(i).name);
        u = fopen(path,'r','ieee-le');
        d = fread(u,4,'int32');
        model = d(1);
        n = d(2);
        np = d(3);
        f = fread(u,[n,4],'double');
        z = fread(u,5,'double');
        a = fread(u,5,'double');
        p = fread(u,np,'double');
        fclose(u);
        f = f(1:min(days,n),:);
        [q,J] = cart_matrix_sim(f,z,a,p,model==1,.001,.001,true);
        [qp,Jp] = cart_matrix_sim(f,z,a,p,model==1,.001,.001,false);
        assert(all(isfinite(q)) && all(isfinite(J),'all'));
        assert(all(isfinite(qp)) && isempty(Jp));
        target = fullfile(result_dir,[files(i).name,'.matlab_matrix_', ...
            num2str(days)]);
        u = fopen(target,'w','ieee-le');
        fwrite(u,[q;J(:)],'double');
        fclose(u);
        u = fopen([target,'.q'],'w','ieee-le');
        fwrite(u,qp,'double');
        fclose(u);

        % R's 30-day Q+J has already been checked against C++; the
        % primal-only C++ reference was saved by test_primal_ar.py.
        if days == 30
            rfile = fullfile(result_dir,[files(i).name,'.r_sparse_30']);
            u = fopen(rfile,'r','ieee-le');
            r = fread(u,inf,'double');
            fclose(u);
            nn = numel(q);
            assert(numel(r) == nn+numel(J));
            qr = r(1:nn);
            jr = r(nn+1:end);
            u = fopen(fullfile(result_dir,'primal_smoke',  [files( ...
                i).name,'.cpp']),'r','ieee-le');
            v = fread(u,inf,'double');
            fclose(u);
            assert(numel(v) == nn+6);
            qref = v(7:end);
            eq = norm(q-qr)/max(norm(qr),eps);
            ej = norm(J(:)-jr)/max(norm(jr),eps);
            ep = norm(qp-qref)/max(norm(qref),eps);
            fprintf('%s | Q %.3e J %.3e primal %.3e\n',  files(i).name, ...
                eq,ej,ep);
            assert(max([eq,ej,ep]) < 1e-8, ...
                'MATLAB 30-day RK2-AR regression discrepancy.');
        else
            fprintf('%s complete\n',files(i).name);
        end
    end
end

