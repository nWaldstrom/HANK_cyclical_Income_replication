import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.colors import colorConverter
#plt.style.use(['plot_style.mplstyle'])
from copy import deepcopy 
# colors = ['#991a00', '#008099', 'forestgreen']

import global_fig_settings  as fsets 

colors = fsets.colors
lstyles = fsets.lstyles
mstyles = fsets.mstyles
markevery = fsets.markevery
lw = fsets.lw
figsize = fsets.figsize
markersize = fsets.markersize
color_legend = True 

var_label = {'r' : r'Real interest rate ($r$)', 
             #'cum_r' : r'Cumulative future $r$ changes', 
             'cum_r' : r'Cumulative future $r$ changes', 
             'Y' : r'Output ($Y$)',
             'C' :r'Consumption ($C$)', 
             'pi' : r'CPI inflation ($\pi$)',
             'w' : r'Real wage ($w$)',
             'div' : 'Profits',
             'E' : 'Nominal exchange rate',
             'Q' : r'Real exchange rate ($Q$)',
             'eps_i' : 'eps_i',
             'I' : r'Investment ($I$)', 
             'pX' : 'pX',
             'VA' : 'GDP',
             'L' : r'Labor ($L$)',
             'inf_cost' : 'Rotemberg loss', 
             'r_ante'  : r'Real interest rate ($r$)',
             'ra' : 'ra',  
             'PX_M_P' : 'PX_M_P',
             'var_logc' : 'Consumption inequality (var log)',
             'NX' : 'Net-exports',
             'Z' : r'Real labor income ($Z$)',
             'tau_c' : 'Capital tax',
             'CH_s' : 'Exports', 
             'piH' : r'Domestic inflation ($\pi_H$)',
             'piF' : 'Foreign inflation',
             'labor_wedge' :'Labor wedge',
             'markups' : 'Markup',
             'PH_P' : 'PH_P', 
             'V' : 'Welfare',
             'pD' : 'pD',
             'piW' : ' Wage Inflation',
             'B' : r'Government debt ($B$)'
             }


varlabels_g = {'pi' : r'Inflation ($\pi$)', 
               'Y' : r'Output ($Y$)', 
                'C' : r'Consumption ($C$)', 
               'Z' : r'Real income ($Z$)', 
               'B' : r'Government debt ($B$)',
               'N' : r'Labor ($L$)', 
                'I' : r'Investment ($I$)', 
               'w' : r'Real wage ($w$)', }



VA_share_list = ['inf_cost']

def plot_variables(ss, mdict, vars, m_labels, ncols, colors, T_plot, pctlist=[], lvllist=[], lstyles=None,
                   lw=2.5, scale=1, fs=16, figsize=(15,3.5), model_list=None, ylim_dict={}, figsize_=None,
                   alphas=None, mark_list=None, markersize=10, leg_outside=False, leg_panel=0, leg_fs=15):

     
    
    num_variables = len(vars)

    fs_y = 13 
    fs_x = 13
    if num_variables==1:
        figsize = (5,3)
    elif num_variables > 1 and (num_variables <= 3):
        figsize = (12,1)
    elif (num_variables > 3)  and (num_variables < 7):
        if ncols==2:
            figsize = (4,3)
        elif ncols == 4:
            mult = 1.3
            figsize = (13*mult,0.8*mult)
            fs_y = 10
        else:
            figsize = (6,2)
    else:
        # figsize = (3,2.5)
        figsize = (3,2.5)

    if figsize_ is not None:
        figsize = figsize_

    
    # Calculate the number of rows needed based on the number of columns
    nrows = (num_variables + ncols - 1) // ncols

    if model_list is None:
        model_list = list(mdict.keys())
    
    if lstyles is None:
        lstyles = ['-'] * 10 
    
    if alphas is None:
        alphas = [1.] * 10 
    
    markevery = 4 
    if mark_list is None:
        mark_list = [None] * 10 
    

    # Create subplots
    # fig, axs = plt.subplots(nrows, ncols, figsize=(figsize[0],figsize[1]))
    # fig, axs = plt.subplots(nrows, ncols, figsize=(nrows*figsize[0],ncols*figsize[1]))

    if figsize_ is not None:
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize)
    else:
        fig, axs = plt.subplots(nrows, ncols, figsize=(nrows*figsize[0],ncols*figsize[1]))
    
    # e over variables and models to plot
    for j,var in enumerate(vars):
        # ax = fig.add_subplot(nrows,ncols,j+1)

        row, col = divmod(j, ncols)
        # ax = axs[row, col]
        if nrows == 1 and ncols > 1:
            ax = axs[j]
        elif ncols == 1:
            ax = axs
        else:
            row, col = divmod(j, ncols)
            ax = axs[row, col]

        if var in var_label:
            ax.set_title(var_label[var], fontsize=fs+3)
        else:
            ax.set_title(var, fontsize=fs+3)

        if var not in lvllist : ax.plot(np.zeros(T_plot), color='black')
        for i,model_ in enumerate(model_list):
            
            if var in VA_share_list:
                dX = scale*mdict[model_][var]*100  / ss[model_].VA 
            elif var in pctlist:
                dX = scale*mdict[model_][var]*100 
            elif var in lvllist:
                dX = scale*(ss[model_].__dict__[var] + mdict[model_][var])*100 
            else:
                try:
                    ssval = ss[model_].__dict__[var]
                    dX = scale*(mdict[model_][var] / ssval)*100 
                except:
                    print(f'No steady state value for {var}')

                    # ssval = ss[model_].__dict__[var]
                    dX = scale*(mdict[model_][var]) 

            markercolor = colorConverter.to_rgba(colors[i], alpha=alphas[i])
            
            if leg_outside:
                if  j > 0:
                    label = None
                else:
                    label = m_labels[model_]
            else:
                label = m_labels[model_]


            try:
                if len(dX) < T_plot:
                    dX = dX + np.zeros(T_plot+2) 
                ax.plot(dX[:T_plot], color=colors[i], label=label, linewidth=lw, 
                        linestyle=lstyles[i], alpha=alphas[i], marker=mark_list[i], 
                        markevery=markevery, markerfacecolor=markercolor, markersize=markersize)
            except:
                ax.plot(dX + np.zeros(T_plot), color=colors[i], label=label, linewidth=lw, 
                        linestyle=lstyles[i], alpha=alphas[i], marker=mark_list[i], 
                        markevery=markevery, markerfacecolor=markercolor)

            # ax.set_title(var, fontsize=14)

            # # axs[i, j].legend()
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.set_xticks(np.arange(0, T_plot, 4))
        if leg_outside:
            # plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=14)
            fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.01), ncol=2, fontsize=15, frameon=True)

        else:
            if j==leg_panel:
                ax.legend(fontsize=leg_fs)
        ax.set_xlim([0-0.2,T_plot-1])
        if var in pctlist:
            ax.set_ylabel('%-points diff. to s.s.', fontsize=fs_y)   
        elif var in lvllist:
            ax.set_ylabel('Level', fontsize=fs_y)  
        else:
            ax.set_ylabel('% diff. to s.s.', fontsize=fs_y)  
        ax.set_xlabel('Quarters', fontsize=fs_x)  

        if var in ylim_dict:
            ax.set_ylim(ylim_dict[var])

        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))

    # Adjust layout
    fig.tight_layout()
    plt.show()
    return fig 



    

# Plot models side by side 
def plot_variables_sbs(ss, mdict, vars, m_labels, par_labels, colors, T_plot, pctlist=[], lvllist=[], lstyles=None,
                   lw=2.5, scale=1, fs=14, figsize=(15,3.5), model_list=None, ylim_dict={}, 
                   alphas=None, mark_list=None, width_per_col=4.2, height_per_row=2.8, 
                   invert=False, align_y_axis=True, leg_panel=0, fs_legend=11, save_name=None):

     
    num_variables = len(vars)
    num_models = len(mdict)
    

    if invert:
        ncols = num_variables
        nrows = num_models
    else:
        ncols = num_models
        nrows = num_variables

    fig_width = ncols * width_per_col
    fig_height = nrows * height_per_row
    figsize = (fig_width, fig_height)

    
    # Calculate the number of rows needed based on the number of columns
    if model_list is None:
        model_list = list(mdict.keys())
    
    if lstyles is None:
        lstyles = ['-'] * 10 
    
    if alphas is None:
        alphas = [1.] * 10 
    
    markevery = 4 
    if mark_list is None:
        mark_list = [None] * 10 
    

    # Create subplots
    y_lim = {}
    for var in vars:
        y_lim[var] = dict(min=np.inf, max=-np.inf)

    fig = plt.figure(figsize=figsize, layout="constrained")
    subfigs = fig.subfigures(nrows=nrows, ncols=1, hspace=0.1, wspace=0.3)
    for i, subfig in enumerate(subfigs):
        model_name = model_list[i]

        subfig.suptitle(model_name, fontsize=16, y=1.05)
        # subfig.subplots_adjust(wspace=0.4)

        axs = subfig.subplots(nrows=1, ncols=ncols)
        
        for j,var in enumerate(vars):
            
            ax = axs[j]

            ax.set_title(var_label[var], fontsize=fs+3)
            if var not in lvllist : ax.plot(np.zeros(T_plot), color='black')

            for r,model_ in enumerate(mdict[model_name]):
            
                if var in VA_share_list:
                    dX = scale*mdict[model_name][model_][var]*100  / ss[model_name][model_].VA 
                elif var in pctlist:
                    dX = scale*mdict[model_name][model_][var]*100 
                elif var in lvllist:
                    dX = scale*(ss[model_name][model_].__dict__[var] + mdict[model_name][model_][var])*100 
                else:
                    ssval = ss[model_name][model_].__dict__[var]
                    dX = scale*(mdict[model_name][model_][var] / ssval)*100 
                
                markercolor = colorConverter.to_rgba(colors[i][r], alpha=alphas[r])

                try:
                    ax.plot(dX[:T_plot], color=colors[i][r], label=par_labels[r], linewidth=lw, 
                            linestyle=lstyles[r], alpha=alphas[r], marker=mark_list[r], 
                            markevery=markevery, markerfacecolor=markercolor)
                except:
                    ax.plot(dX + np.zeros(T_plot), color=colors[i][r], label=par_labels[r], linewidth=lw, 
                            linestyle=lstyles[r], alpha=alphas[r], marker=mark_list[r], 
                            markevery=markevery, markerfacecolor=markercolor)
                
                ymin, ymax = ax.get_ylim()
                y_lim[var]['min'] = np.fmin(ymin, y_lim[var]['min'])
                y_lim[var]['max'] = np.fmax(ymax, y_lim[var]['max'])



    for i, subfig in enumerate(subfigs):
        model_name = model_list[i]
    
        # Loop through model (e.g HANK/RANK)
        for j,var in enumerate(vars):
            ax = subfig.axes[j]

            if align_y_axis:
                ax.set_ylim([y_lim[var]['min'], y_lim[var]['max']])

            ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            ax.set_xticks(np.arange(0, T_plot, 4))

            if j==leg_panel:
                ax.legend(loc='best', fontsize=fs_legend)

            ax.set_xlim([0-0.2,T_plot-1])
            if var in pctlist:
                ax.set_ylabel('%-points diff. to s.s.', fontsize=fs)   
            elif var in lvllist:
                ax.set_ylabel('Level', fontsize=fs)  
            else:
                ax.set_ylabel('% diff. to s.s.', fontsize=fs)  
            if i == nrows-1 : ax.set_xlabel('Quarters', fontsize=fs)  

            if var in ylim_dict:
                ax.set_ylim(ylim_dict[var])

            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        

    # Adjust layout
    # fig.tight_layout()
    # fig.subplots_adjust(hspace=1.6, wspace=0.3)
    # fig.subplots_adjust(wspace=0.3)
        
    # plt.subplots_adjust(hspace=1.6, wspace=0.3)

    if save_name is not None:
        fig.savefig(f'figs/'+save_name +'.pdf', bbox_inches='tight')

        # Save each row separately
        for i, subfig in enumerate(subfigs):
            model_name = model_list[i]
            bbox = subfig.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig('figs/'+save_name+f'_{model_name}' +'.pdf', bbox_inches=bbox)

    plt.show()

    return fig 


def _decomp_mc(endo, prod, eX, chi, nu, alpha_L):
    w = endo['w']
    PH_P = endo['PH_P']
    PX_M_P = endo['PX_M_P']
    P_XH = PH_P
    pX = (chi * P_XH ** (1 - eX) + (1 - chi) * PX_M_P ** (1 - eX)) ** (1 / (1 - eX))
    exp = (nu - 1) / nu
    # Calculate mc
    mc =  (((1 - alpha_L) ** (1 / nu) * ((1 - alpha_L) * (pX ) ** (-nu)) ** exp + alpha_L ** (1 / nu) * ( (w)**(-nu) * alpha_L / (prod**(1-nu))  * prod) ** exp))**(-1/(nu*exp))
    return mc

def convert_2lvl(ss, sol):
    outdict = deepcopy(sol) 
    for key in sol:
        try:
            outdict[key] = ss.__dict__[key] + outdict[key]
        except:
            outdict[key] =  outdict[key]
    return outdict


def mc_decomp(model, sol):

    prod, eX, chi, nu, alpha_L = model.par.prod, model.par.eX, model.par.chi, model.par.nu, model.par.alpha_L

    ss_loc = model.ss 
    # ss_loc = model.ss_opt 

    soldict_lvl = convert_2lvl(ss_loc, sol)

    prices_list = ['w', 'PH_P', 'PX_M_P']
    mc_decomp = {}
    endo_ss = dict(w=ss_loc.w,PH_P=ss_loc.PH_P,PX_M_P=ss_loc.PX_M_P)
    for key in prices_list:
        endo_copy = endo_ss.copy()
        endo_copy[key] = soldict_lvl[key].copy()
        mc_decomp[key] = _decomp_mc(endo_copy, prod, eX, chi, nu, alpha_L) / model.ss.mc - 1 
    
    mc_decomp['mc'] = np.sum(np.vstack([mc_decomp[x] for x in prices_list]),axis=0) 
    mc_decomp['piH'] = sol['piH'].copy()
    # mc_decomp = sol['markup'].copy()
    return mc_decomp

def plot_mc_decomp(model_dict, sol_dict, tplot=21, fontsize=14, hatchcycle=None, 
                   alpha=0.7, colors=None, plot_total=True, plot_test=False, figsize=None, 
                   title_dict=None, align_yaxis=False):

    # get mc decomp 
    mc_dict_model = {}
    for m in model_dict:
        mc_dict_model[m] = mc_decomp(model_dict[m], sol_dict[m])
        
    xaxis = np.arange(tplot)
    
    
    nrows = 1
    ncols = len(model_dict)
    if figsize is None : figsize = (6,4)
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize)
    labels = [r'$w$', r'$P_{X,D}$', r'$P_{X,F}$']

    prices_list = ['w', 'PH_P', 'PX_M_P']
    key_list = prices_list + ['mc']

    y_lim= dict(min=np.inf, max=-np.inf)
    for j,m in enumerate(model_dict):
        
        try:
            ax = axs[j]
        except:
            ax = axs
        ax.plot(np.zeros(tplot), color='black')
        y_offset_pos, y_offset_neg = 0, 0
        for ii, i in enumerate(key_list):
            if i != 'mc':
                D = mc_dict_model[m][i][:tplot] * 100 # current contribution
                y_offset = (D > 0) * y_offset_pos + (D < 0) * y_offset_neg
                y_offset_pos_ = y_offset_pos + np.maximum(D,0)
                y_offset_neg_ = y_offset_neg - np.maximum(-D,0)
                if np.max(np.maximum(D,0)) > 0:
                    lw_pos = 2.5
                else:
                    lw_pos = 0.
                if np.max(np.maximum(-D,0)) > 0:
                    lw_neg = 2.5
                else:
                    lw_neg = 0.

                ax.fill_between(xaxis, y_offset_pos, y_offset_pos_, color=colors[ii], label=labels[ii], alpha=alpha, linewidth=lw_pos)
                ax.fill_between(xaxis, y_offset_neg, y_offset_neg_, color=colors[ii], alpha=alpha, linewidth=lw_neg)
                y_offset_pos = y_offset_pos_
                y_offset_neg = y_offset_neg_

            elif plot_total:
                D = mc_dict_model[m][i][:tplot] * 100
                ax.plot(xaxis, D, color='black', ls='--', linewidth=3.1, fillstyle=None, label='Marginal cost')
        
        if plot_test:
            mc_test = 1/(model_dict[m].par.markup + sol_dict[m]['markups']) / model_dict[m].ss.mc -1
            ax.plot(xaxis, mc_test[:tplot] * 100, ':', lw=3.3, label='Test')

        ymin, ymax = ax.get_ylim()
        y_lim['min'] = np.fmin(ymin, y_lim['min'])
        y_lim['max'] = np.fmax(ymax, y_lim['max'])

        ax.set_xlim(xaxis[0], xaxis[-1])
        # ax.set_ylim(-1.6, 0.4)

        #ax.legend(framealpha=1)

        ax.set_xlabel('Quarters', fontsize=fontsize-2)        
        ax.set_ylabel('% diff. to s.s.', fontsize=fontsize-2)        

        ax.set_xticks(np.arange(0, tplot-1, 4))
        if title_dict is None : 
            ax.set_title(m, fontsize=fontsize-1) 
        else:
            ax.set_title(title_dict[m], fontsize=fontsize-1) 
        

        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    
    
        # if ylims:
        #     ax.set_ylim(ylims)

        if j==0:
            ax.legend(loc='best',  fontsize=fontsize-3)

    if align_yaxis:
        for j,m in enumerate(model_dict):
            try:
                ax = axs[j]
            except:
                ax = axs    
            ax.set_ylim([y_lim['min'],y_lim['max']])


    # plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
    #             fancybox=True, shadow=False, ncol=4, fontsize=fontsize)

    plt.tight_layout()
    return fig 


def plot_irfs_multi_panels(models, var_list, frame_titles, var_names, pctp_list=[], figsize=[4.3, 3.6], 
                    T_plot=30, colors=None, labels=None, scales=None, lstyles=None, fontsize=13, leg_outside=False,  
                    mstyles=None, lw = 2.6, markevery=4,framealpha=1, legend_panel=[0], equal_axis=False, 
                    ylim_pct=1.2, markersize=7, right_axis_vars=[], 
                    var_list_spec=None, ylim_hard=None, zero_line=True):
    # figure settings 
    maxrow = 3 
    N = len(models)

    
    if colors is None:
        colors = fsets.colors
    if labels is None:
        labels = var_list
        
    if lstyles is None:
        lstyles = ['-', '-', 'dashdot', '-']
    if mstyles is None:
        mstyles = [None, '.', None, 's']

    if scales is None:
        scales = np.ones(N)

    if var_list_spec is None:
        var_list_spec = [var_list for i in range(len(models))]
    
    if isinstance(markersize, int):
        markersize = [markersize]*5

    num = N
    nrows = num//maxrow+1
    ncols = np.fmin(num,maxrow)
    if num%maxrow == 0: nrows -= 1
    if figsize is None:
        fig = plt.figure(figsize=(4.3*ncols,3.6*nrows))
    else:
        fig, ax = plt.subplots(1, N, figsize=(figsize[0]*ncols,figsize[1]*nrows))
        # fig = plt.figure(figsize=(figsize[0]*ncols,figsize[1]*nrows))
    
    maxy = -np.inf 
    miny = np.inf 
    ax_rhs_list = []
    for i in range(N): # Number of panels 
        #ax = fig.add_subplot(nrows,ncols,i+1)
        ss = models[i]['ss']
        irfs = models[i]['irfs']
        for j in range(len(var_list)):  
            var = var_list[j]
            if var in var_list_spec[i]:
                    
                if var in pctp_list:
                    dX = scales[i] * irfs[var]*100
                    ax[i].set_ylabel('%-points diff. to s.s.', fontsize=fontsize)   
                elif var == 'Z':
                    dX = scales[i] * irfs[var]/ss['Y']*100
                    ax[i].set_ylabel('% diff. to s.s.', fontsize=fontsize)  
                elif var == 'div':
                    dX = scales[i] * irfs[var]/ss['Y']*100
                    ax[i].set_ylabel('% diff. to s.s.', fontsize=fontsize)  
                else:
                    dX = scales[i] * irfs[var]/ss[var]*100
                    ax[i].set_ylabel('% diff. to s.s.', fontsize=fontsize)  
                
                if var in right_axis_vars:
                    ax2 = ax[i].twinx()
                    ax_rhs_list.append(ax2)
                    ax2.plot(dX[:T_plot], color=colors[j], label=labels[j], linewidth=lw, linestyle=lstyles[j], marker=mstyles[j], markevery=markevery, markersize=markersize[j])
                    ax[i].plot([], color=colors[j], label=labels[j], linewidth=lw, linestyle=lstyles[j], marker=mstyles[j], markevery=markevery, markersize=markersize[j])
                    ax2.grid(False)

                else:
                    if np.max(dX[:T_plot]) > maxy: maxy = np.max(dX[:T_plot]) 
                    if np.min(dX[:T_plot]) < miny: miny = np.min(dX[:T_plot]) 
                    ax[i].plot(dX[:T_plot], color=colors[j], label=labels[j], linewidth=lw, linestyle=lstyles[j], marker=mstyles[j], markevery=markevery, markersize=markersize[j])
                
        ax[i].set_xlabel('Quarters', fontsize=fontsize)          
        if zero_line: ax[i].plot(np.zeros(T_plot), '-', color='black')

        ax[i].set_xticks(np.arange(0, T_plot-1, 4))
        ax[i].xaxis.set_major_locator(plt.MaxNLocator(5))
        ax[i].yaxis.set_major_locator(plt.MaxNLocator(4))
        
        ax[i].set_xlim([0-0.2,T_plot-1])

        ax[i].set_title(frame_titles[i], fontsize=14)   
        if len(var_list)>1:
            if leg_outside:
                ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), framealpha=framealpha,
                            fancybox=True, shadow=False, ncol=2, fontsize=fontsize, frameon=True)
            else:
                if i in legend_panel:
                    ax[i].legend(frameon=True, fontsize=fontsize+2)

                    if color_legend:
                        handles, labels_ = ax[i].get_legend_handles_labels()
                        leg = ax[i].legend(handles, labels_, frameon=True, fontsize=fontsize+2)

                        for text, handle in zip(leg.get_texts(), handles):
                            if hasattr(handle, "get_color"):
                                text.set_color(handle.get_color())

    if equal_axis:
        for i in range(N): # Number of panels 
            ax[i].set_ylim([miny*ylim_pct,maxy*ylim_pct])


            for j in range(len(var_list)):  
                var = var_list[j]
                if var in right_axis_vars:
                    ax2 = ax_rhs_list[i]
                    mL, ML = ax[i].get_ylim() ; Lticks = ax[i].get_yticks()
                    mR, MR = ax2.get_ylim() ; Rticks = ax2.get_yticks()

                    wL = abs(mL)/(ML+abs(mL))
                    wR = abs(mR)/(MR+abs(mR))

                    MR = (mR*ML/mL if wL<=wR else MR      )
                    mR = (mR       if wL<=wR else MR*mL/ML)

                    # ax[i].set_ylim(mL,ML) ; ax[i].set_yticks(Lticks)
                    ax2.set_ylim(mR,MR) 
                    #ax2.set_yticks(Rticks)
                    ax2.yaxis.set_major_locator(plt.MaxNLocator(4))

    if ylim_hard is not None:
        for i in range(N): # Number of panels  
            ax[i].set_ylim(ylim_hard)


    plt.tight_layout()
    plt.show()
    
    return fig



def plot_irfs_parvary(models, var_list, pctp_list=[], figsize=None, T_plot=30, colors=None, scale_var=None, scale_val=None, scales=None,
              labels=None, LP=None, scale=1., SE=None, legend_panel=0, div_scale=True, maxrow=3, leg_outside=False, lstyles=None, 
              mstyles=None, lw = 2.4, markevery=4, monotone=False, monotonecol=0, 
              seq_col=False, markersize=20, ncol_leg=2,   
              leg_fontsize=None, label_list=None, flip_colors=False, do_zero_line=True,fontsize=13):
    
    fs_title = 16

    if seq_col:

        if len(models) <= 4:
            colors_ =  [colors[0], colors[3], colors[2], colors[1]]
        else:
            colors_  = ['#5581bb', '#5d8fc5', '#66a0ce', '#6fa6cd', 
                        '#8ab7d8', '#9ac6e0', '#abcfe4', '#caafbc', 
                        '#e19c94', '#f4ba9d', '#e8a085', '#dc8473', 
                        '#c97976', '#ad6d77', '#a36779'] # stacked_colors
            

        alpha = np.ones(len(models))
        markers_ =  [None]*len(models)   
        markers_[-1] = 'd'
        lstyles =  ['-']*len(models)   

    elif monotone:
        colors_ = [colors[monotonecol]]*len(models)
        # alpha = np.linspace(1, 0.3, len(models)) 
        alpha = np.linspace(0.2,0.99, len(models))
        markers_ = [None]*len(models)   
    else:
        colors_ = colors 
        alpha = np.ones(len(models))
        markers_ = mstyles 

    if labels is None:
        labels = ['']*len(models)
        
    # fontsize = 13

    if leg_fontsize is None:
        leg_fontsize = fontsize

    # lstyles = ['-', '--', 'dashdot', ':']
    if lstyles is None:
        lstyles = ['-', '-', 'dashdot', '-']
    if mstyles is None:
        mstyles = [None, '.', None, '.']
    
    if monotone:
        lstyles = ['-']*len(models)
    if seq_col:
        lstyles = ['-']*len(models)
    
    if isinstance(markersize, int):
        markersize = [markersize]*30

    num = len(var_list)
    nrows = num//maxrow+1
    ncols = np.fmin(num,maxrow)
    if num%maxrow == 0: nrows -= 1
    if figsize is None:
        #fig = plt.figure(figsize=(4.8*ncols,4.8*nrows))
        fig, axs = plt.subplots(nrows, ncols, figsize=(figsize[0]*ncols,figsize[1]*nrows))
    else:
        # fig = plt.figure(figsize=(figsize[0]*ncols,figsize[1]*nrows))
        fig, axs = plt.subplots(nrows, ncols, figsize=(figsize[0]*ncols,figsize[1]*nrows))

    
    if flip_colors:
        col_local = colors_[:num+1]
        colors_ = np.flip(col_local)
        markers_ = np.flip(markers_[:num+1])
        lstyles = np.flip(lstyles[:num+1])


    for i in range(num):
        row, col = divmod(i, ncols)
        # ax = axs[row, col]
        if nrows == 1 and ncols == 1: 
            ax = axs#[i]
        elif nrows == 1: 
            ax = axs[i]
        else:
            row, col = divmod(i, ncols)
            ax = axs[row, col]

        #ax = axs[i]
        if do_zero_line : ax.plot(np.zeros(T_plot), '-', color='black')
        var = var_list[i]
        for j in range(len(models)): 
            if scale_var is not None:
                key = list(scale_var.keys())[0]
                if np.isclose(models[j]['ss'][key],0.):
                    InitShock = models[j]['irfs'][key]
                else:
                    InitShock = models[j]['irfs'][key]/models[j]['ss'][key]
                scale_val_eff = scale_var[key] / InitShock[0]        
            
            elif scale_val is None and scales is not None:
                scale_val_eff = scales[j] 
            else: 
                scale_val_eff = 1. 
            
            if var == 'div' and div_scale:
                ss_div =  models[j]['ss']['VA']
                dX = scale * scale_val_eff * models[j]['irfs'][var]/ss_div*100
                ax.set_ylabel('% diff. to s.s.', fontsize=fontsize)      
            elif var in pctp_list:
                dX = scale * scale_val_eff * models[j]['irfs'][var]*100
                ax.set_ylabel('%-points diff. to s.s.', fontsize=fontsize)   
            else:
                if var not in models[j]['irfs']:
                    dX = np.zeros(200)
                else:
                    models[j]['ss'][var] 
                    models[j]['irfs']
                    dX = scale * scale_val_eff * models[j]['irfs'][var]/models[j]['ss'][var]*100

                ax.set_ylabel('% diff. to s.s.', fontsize=fontsize)     

            if label_list is not None:
                if j in label_list:
                    label_ = labels[j]
                else:
                    label_ = None 
            else:
                label_ = labels[j]

            if leg_outside:
                if i>0:
                    ax.plot(dX[:T_plot], color=colors_[j], label=None, linewidth=lw, linestyle=lstyles[j], marker=markers_[j], markevery=markevery, alpha=alpha[j], markersize=markersize[j])
                else:

                    ax.plot(dX[:T_plot], color=colors_[j], label=label_, linewidth=lw, linestyle=lstyles[j], marker=markers_[j], markevery=markevery, alpha=alpha[j], markersize=markersize[j])
            else:

                ax.plot(dX[:T_plot], color=colors_[j], label=label_, linewidth=lw, linestyle=lstyles[j], marker=markers_[j], markevery=markevery, alpha=alpha[j], markersize=markersize[j])

        ax.set_xlabel('Quarters', fontsize=fontsize)          
        ax.set_xlim(0-0.2, T_plot-1)
        #ax.set_xticks(np.arange(0, T_plot, 4))
        ax.set_xticks(np.arange(0, T_plot, 4))

        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))

        try:
            ax.set_title(varlabels_g[var], fontsize=fs_title)  
        except:
            ax.set_title(var, fontsize=fs_title) 

        # if var_names is None:
        #     ax.set_title(varlabels_g[var], fontsize=fs_title)  
        # else:
        #     ax.set_title(var_names[i], fontsize=fs_title)    

        if len(models)>1:
            if leg_outside:
                # fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.01), framealpha=framealpha,
                #             fancybox=True, shadow=False, ncol=2, fontsize=fontsize, frameon=True)
                fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.01), ncol=ncol_leg, fontsize=fontsize, frameon=True)
            else:
                if i == legend_panel:
                    leg = ax.legend(frameon=True, fontsize=leg_fontsize)

            # leg = ax.legend(handles, labels_, frameon=True, fontsize=fontsize+2)
            if color_legend:
                handles = leg.legend_handles if hasattr(leg, "legend_handles") else leg.legendHandles

                for text, handle in zip(leg.get_texts(), handles):
                    text.set_color(handle.get_color())

    plt.tight_layout()
    
    return fig